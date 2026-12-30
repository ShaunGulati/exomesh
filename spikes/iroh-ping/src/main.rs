use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use iroh::endpoint::{Connection, PathList, presets};
use iroh::{Endpoint, EndpointAddr, RelayMode};
use n0_future::StreamExt;
use serde::Serialize;

const ALPN: &[u8] = b"exomesh/phase0/1";
/// Protocol-level frame cap (16 MiB) for Phase 0 sanitization test.
const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Serialize)]
struct BenchSummary {
    mode: String,
    path_kind: String,
    server_ip_addrs_advertised: usize,
    client_ip_addrs_advertised: usize,
    samples: usize,
    payload_bytes: usize,
    rtt_p50_ms: f64,
    rtt_p95_ms: f64,
    rtt_p99_ms: f64,
    throughput_mb_s: f64,
}

async fn build_endpoint(relay_only: bool) -> Result<Endpoint> {
    let mut builder = Endpoint::builder(presets::N0).alpns(vec![ALPN.to_vec()]);
    if relay_only {
        builder = builder.relay_mode(RelayMode::Default).clear_ip_transports();
    } else {
        builder = builder.relay_mode(RelayMode::Default);
    }
    let ep = builder
        .bind()
        .await
        .context("failed to bind iroh endpoint")?;
    Ok(ep)
}

fn ip_addr_count(addr: &EndpointAddr) -> usize {
    addr.ip_addrs().count()
}

fn summarize_paths(paths: &PathList<'_>) -> String {
    let has_ip = paths.iter().any(|p| p.is_ip() && p.is_selected());
    let has_relay = paths.iter().any(|p| p.is_relay() && p.is_selected());
    match (has_ip, has_relay) {
        (true, _) => "direct-ip".to_string(),
        (false, true) => "relay-only".to_string(),
        (false, false) => {
            if paths.iter().any(|p| p.is_ip()) {
                "ip-candidate".to_string()
            } else if paths.iter().any(|p| p.is_relay()) {
                "relay-candidate".to_string()
            } else {
                "unknown".to_string()
            }
        }
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * (sorted.len().saturating_sub(1) as f64)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

async fn handle_server_conn(conn: Connection) -> Result<()> {
    loop {
        let (mut send, mut recv) = match conn.accept_bi().await {
            Ok(pair) => pair,
            Err(_) => break,
        };
        tokio::spawn(async move {
            let mut len_buf = [0u8; 4];
            if recv.read_exact(&mut len_buf).await.is_err() {
                return;
            }
            let frame_len = u32::from_le_bytes(len_buf) as usize;
            // Strict frame-size sanitization before allocating.
            if frame_len > MAX_FRAME_BYTES {
                let _ = send.write_all(&u32::MAX.to_le_bytes()).await;
                let _ = send.finish();
                return;
            }
            let mut payload = vec![0u8; frame_len];
            if recv.read_exact(&mut payload).await.is_err() {
                return;
            }
            if send.write_all(&len_buf).await.is_err() {
                return;
            }
            if send.write_all(&payload).await.is_err() {
                return;
            }
            let _ = send.finish();
        });
    }
    Ok(())
}

async fn run_echo_probe(
    conn: &Connection,
    payload_bytes: usize,
    samples: usize,
) -> Result<Vec<f64>> {
    let payload = vec![0xA5u8; payload_bytes];
    let len_header = (payload_bytes as u32).to_le_bytes();
    let mut rtts_ms = Vec::with_capacity(samples);

    // One warmup round-trip to settle congestion window & path selection.
    let (mut send, mut recv) = conn.open_bi().await?;
    send.write_all(&len_header).await?;
    send.write_all(&payload).await?;
    send.finish()?;
    let mut hdr = [0u8; 4];
    recv.read_exact(&mut hdr).await?;
    let n = u32::from_le_bytes(hdr) as usize;
    if n != payload_bytes {
        bail!("warmup echo mismatch: expected {payload_bytes}, got {n}");
    }
    let mut buf = vec![0u8; n];
    recv.read_exact(&mut buf).await?;

    for _ in 0..samples {
        let start = Instant::now();
        let (mut send, mut recv) = conn.open_bi().await?;
        send.write_all(&len_header).await?;
        send.write_all(&payload).await?;
        send.finish()?;

        let mut hdr = [0u8; 4];
        recv.read_exact(&mut hdr).await?;
        let n = u32::from_le_bytes(hdr) as usize;
        if n != payload_bytes {
            bail!("echo mismatch: expected {payload_bytes}, got {n}");
        }
        recv.read_exact(&mut buf).await?;
        rtts_ms.push(start.elapsed().as_secs_f64() * 1000.0);
    }

    rtts_ms.sort_by(|a, b| a.total_cmp(b));
    Ok(rtts_ms)
}

async fn test_oversize_rejected(conn: &Connection) -> Result<()> {
    let (mut send, mut recv) = conn.open_bi().await?;
    let bad_len = ((MAX_FRAME_BYTES as u32) + 1024).to_le_bytes();
    send.write_all(&bad_len).await?;
    send.finish()?;
    let mut reply = [0u8; 4];
    recv.read_exact(&mut reply).await?;
    if u32::from_le_bytes(reply) != u32::MAX {
        bail!("server did not reject oversized frame");
    }
    Ok(())
}

async fn run_bench_against(
    client: &Endpoint,
    target: EndpointAddr,
    mode: &str,
    server_ip_count: usize,
    samples: usize,
    payloads: &[usize],
) -> Result<Vec<BenchSummary>> {
    let conn = client.connect(target, ALPN).await?;

    // Give hole-punching a brief window in direct mode to upgrade path if possible.
    if mode == "standard-direct" {
        let mut path_stream = conn.paths_stream();
        let deadline = tokio::time::sleep(Duration::from_millis(1200));
        tokio::pin!(deadline);
        loop {
            tokio::select! {
                _ = &mut deadline => break,
                maybe_paths = path_stream.next() => {
                    match maybe_paths {
                        Some(paths) if paths.iter().any(|p| p.is_ip() && p.is_selected()) => break,
                        Some(_) => continue,
                        None => break,
                    }
                }
            }
        }
    }

    let path_kind = summarize_paths(&conn.paths());
    if mode == "relay-privacy" && path_kind == "direct-ip" {
        bail!("relay-privacy mode unexpectedly selected a direct IP path!");
    }

    let client_ip_count = ip_addr_count(&client.addr());
    test_oversize_rejected(&conn).await?;

    let mut summaries = Vec::new();
    for &payload_bytes in payloads {
        let rtts = run_echo_probe(&conn, payload_bytes, samples).await?;
        let p50 = percentile(&rtts, 50.0);
        let p95 = percentile(&rtts, 95.0);
        let p99 = percentile(&rtts, 99.0);
        // Round-trip transfers 2 * payload_bytes across both directions.
        let throughput_mb_s = if p50 > 0.0 {
            ((2.0 * payload_bytes as f64) / 1_000_000.0) / (p50 / 1000.0)
        } else {
            0.0
        };
        summaries.push(BenchSummary {
            mode: mode.to_string(),
            path_kind: path_kind.clone(),
            server_ip_addrs_advertised: server_ip_count,
            client_ip_addrs_advertised: client_ip_count,
            samples,
            payload_bytes,
            rtt_p50_ms: (p50 * 100.0).round() / 100.0,
            rtt_p95_ms: (p95 * 100.0).round() / 100.0,
            rtt_p99_ms: (p99 * 100.0).round() / 100.0,
            throughput_mb_s: (throughput_mb_s * 100.0).round() / 100.0,
        });
    }

    conn.close(0u32.into(), b"done");
    Ok(summaries)
}

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("self-test");
    let relay_only = args.iter().any(|a| a == "--relay-only");

    match cmd {
        "server" => {
            let ep = build_endpoint(relay_only).await?;
            ep.online().await;
            let addr = ep.addr();
            eprintln!(
                "Listening (relay_only={relay_only}, advertised_ip_addrs={})",
                ip_addr_count(&addr)
            );
            println!("{}", serde_json::to_string(&addr)?);
            while let Some(incoming) = ep.accept().await {
                if let Ok(conn) = incoming.await {
                    tokio::spawn(async move {
                        let _ = handle_server_conn(conn).await;
                    });
                }
            }
        }
        "client" => {
            let addr_json = args
                .get(2)
                .context("usage: iroh-ping client <addr-json> [--relay-only]")?;
            let target: EndpointAddr = serde_json::from_str(addr_json)?;
            let server_ips = ip_addr_count(&target);
            let client = build_endpoint(relay_only).await?;
            client.online().await;
            let mode = if relay_only {
                "relay-privacy"
            } else {
                "standard-direct"
            };
            // 64 B ping, 14 KiB single-stream decode, 40 KiB DeepSeek V4.1 hc_mult=4 decode, 1 MiB prefill chunk
            let payloads = [64, 14_336, 40_960, 1_048_576];
            let res = run_bench_against(&client, target, mode, server_ips, 15, &payloads).await?;
            println!("{}", serde_json::to_string_pretty(&res)?);
            client.close().await;
        }
        "self-test" => {
            // Test 1: Standard direct mode (local loopback / hole-punch).
            let srv_direct = build_endpoint(false).await?;
            let cli_direct = build_endpoint(false).await?;
            let srv_addr = srv_direct.addr();
            let srv_ips = ip_addr_count(&srv_addr);
            let srv_task = tokio::spawn({
                let ep = srv_direct.clone();
                async move {
                    if let Some(incoming) = ep.accept().await
                        && let Ok(conn) = incoming.await
                    {
                        let _ = handle_server_conn(conn).await;
                    }
                }
            });
            let payloads = [64, 14_336, 40_960, 1_048_576];
            let direct_res = run_bench_against(
                &cli_direct,
                srv_addr,
                "standard-direct",
                srv_ips,
                15,
                &payloads,
            )
            .await?;
            cli_direct.close().await;
            srv_direct.close().await;
            let _ = srv_task.await;

            // Test 2: Relay-only privacy configuration check (zero IP transports!).
            let srv_relay = build_endpoint(true).await?;
            let cli_relay = build_endpoint(true).await?;
            let relay_srv_ips = ip_addr_count(&srv_relay.addr());
            let relay_cli_ips = ip_addr_count(&cli_relay.addr());
            if relay_srv_ips != 0 || relay_cli_ips != 0 {
                bail!(
                    "expected 0 advertised IP addrs in relay-privacy mode, got srv={relay_srv_ips}, cli={relay_cli_ips}"
                );
            }
            cli_relay.close().await;
            srv_relay.close().await;

            println!("{}", serde_json::to_string_pretty(&direct_res)?);
            println!(
                "RELAY_PRIVACY_CHECK: OK (server_ip_addrs={relay_srv_ips}, client_ip_addrs={relay_cli_ips})"
            );
            println!("OVERSIZE_FRAME_REJECTION: OK (max={MAX_FRAME_BYTES} bytes)");
        }
        other => bail!("unknown subcommand: {other}"),
    }

    Ok(())
}
