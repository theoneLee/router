use super::*;
use crate::core::WorkerType;
use crate::routers::http::vllm_pd_router::VllmPDRouter;

#[tokio::test]
async fn role_changes_and_ambiguity_reconcile_the_actual_pd_pools() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let app = axum::Router::new()
            .route(
                "/metrics",
                axum::routing::get(|| async {
                    "vllm:requests{engine=\"0\"} 0\nvllm:requests{engine=\"1\"} 0"
                }),
            )
            .fallback(|| async { axum::Json(serde_json::json!({})) });
        axum::serve(listener, app).await.unwrap();
    });
    let ctx = test_context();
    let router: Arc<dyn RouterTrait> =
        Arc::new(VllmPDRouter::new(vec![], vec![], None, &ctx).await.unwrap());
    let config = ServiceDiscoveryConfig {
        port,
        decode_selector: HashMap::from([("decode".into(), "yes".into())]),
        ..create_pd_config()
    };
    let prefill = create_pd_k8s_pod("worker", "127.0.0.1", "prefill", Some(9001));
    let mut both = prefill.clone();
    both.metadata
        .labels
        .as_mut()
        .unwrap()
        .insert("decode".into(), "yes".into());
    let mut decode = both.clone();
    decode.metadata.labels.as_mut().unwrap().remove("component");
    let mut unready = decode.clone();
    unready.status.as_mut().unwrap().conditions = None;
    let changed = create_pd_k8s_pod("worker", "127.0.0.1", "prefill", Some(9002));
    let p = |port| {
        Some(WorkerType::Prefill {
            bootstrap_port: Some(port),
        })
    };
    let d = || Some(WorkerType::Decode);
    let mut state = PodMembership::default();
    let tracked = PodTracker::default();
    for (event, expected) in [
        (Event::Apply(both.clone()), None),
        (Event::Apply(prefill.clone()), p(9001)),
        (Event::Apply(changed), p(9002)),
        (Event::Apply(both.clone()), None),
        (Event::Apply(decode.clone()), d()),
        (Event::Apply(unready), None),
        (Event::Apply(decode.clone()), d()),
        (Event::Apply(prefill), p(9001)),
        (Event::Apply(decode), d()),
        (Event::Init, d()),
        (Event::InitApply(both), d()),
        (Event::InitDone, None),
    ] {
        process_watch_event(event, &mut state, &config, &tracked, &router).await;
        let mut workers = ctx.worker_registry.get_prefill_workers();
        workers.extend(ctx.worker_registry.get_decode_workers());
        // One discovery registration owns both DP ranks.
        assert_eq!(
            tracked.lock().unwrap().len(),
            usize::from(expected.is_some())
        );
        if let Some(role) = expected {
            assert_eq!(workers.len(), 2);
            assert!(workers.iter().all(|worker| worker.worker_type() == role));
            let ranks: BTreeSet<_> = workers.iter().map(|worker| worker.dp_rank()).collect();
            assert_eq!(ranks, BTreeSet::from([Some(0), Some(1)]));
        } else {
            assert!(workers.is_empty());
        }
    }
}

#[tokio::test]
async fn disabled_discovery_leaves_static_and_manual_workers_available() {
    use crate::routers::http::router::Router;

    let mut urls = Vec::new();
    for _ in 0..2 {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        urls.push(format!("http://{}", listener.local_addr().unwrap()));
        tokio::spawn(async move {
            let app = axum::Router::new().fallback(|| async { axum::Json(serde_json::json!({})) });
            axum::serve(listener, app).await.unwrap();
        });
    }
    let router: Arc<dyn RouterTrait> = Arc::new(
        Router::new(vec![urls[0].clone()], &test_context())
            .await
            .unwrap(),
    );
    assert!(
        start_service_discovery(ServiceDiscoveryConfig::default(), router.clone())
            .await
            .is_err()
    );
    router.add_worker(&urls[1]).await.unwrap();
    let mut registered = router.get_worker_urls();
    registered.sort();
    urls.sort();
    assert_eq!(registered, urls);
}

// Check the actual HTTP destinations, including a role swap without an IP change.
#[tokio::test]
async fn completion_follows_the_new_roles_after_relabeling() {
    use axum::{routing::post, Json};
    use serde_json::{json, Value};
    use tokio::net::TcpListener;

    let a = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = a.local_addr().unwrap().port();
    let b = TcpListener::bind(("127.0.0.2", port)).await.unwrap();
    let calls = Arc::new(Mutex::new(Vec::new()));
    for (name, listener) in [("a", a), ("b", b)] {
        let seen = calls.clone();
        let app = axum::Router::new()
            .route(
                "/v1/completions",
                post(move |Json(body): Json<Value>| {
                    let seen = seen.clone();
                    async move {
                        let prefill = body["kv_transfer_params"]["do_remote_decode"] == true;
                        seen.lock().unwrap().push((name, prefill));
                        Json(
                            json!({"choices":[{"text":"ok","index":0,"finish_reason":"stop"}],
                    "kv_transfer_params":{"do_remote_prefill":true}}),
                        )
                    }
                }),
            )
            .fallback(|| async { Json(json!({})) });
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    }
    let ctx = test_context();
    let router: Arc<dyn RouterTrait> =
        Arc::new(VllmPDRouter::new(vec![], vec![], None, &ctx).await.unwrap());
    let config = ServiceDiscoveryConfig {
        port,
        ..create_pd_config()
    };
    let mut state = PodMembership::default();
    let tracked = PodTracker::default();
    let request =
        serde_json::from_value(json!({"model":"test","prompt":"hi","max_tokens":4})).unwrap();
    for (p, d) in [("a", "b"), ("b", "a")] {
        for (name, ip) in [("a", "127.0.0.1"), ("b", "127.0.0.2")] {
            let role = if name == p { "prefill" } else { "decode" };
            let mut pod = create_pd_k8s_pod(name, ip, role, None);
            pod.metadata.uid = Some(name.into());
            process_watch_event(Event::Apply(pod), &mut state, &config, &tracked, &router).await;
        }
        let response = router.route_completion(None, &request, None).await;
        assert!(response.status().is_success(), "{}", response.status());
        assert_eq!(
            calls.lock().unwrap().drain(..).collect::<Vec<_>>(),
            [(p, true), (d, false)]
        );
    }
}
