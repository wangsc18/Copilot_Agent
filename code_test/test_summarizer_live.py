"""实时测试 ①：Summarizer 在真实 X-Plane 连续运行。

直接复用 FlightStateMonitor（已验证的 2Hz 采样），每 3 秒打印一次
StateSummarizer 的滑动窗口摘要（趋势 + 突变）。

用法（X-Plane 已启动 + 飞行中）：
  python code_test/test_summarizer_live.py

Ctrl+C 停止。
"""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from agent_core.copilot_state_monitor import FlightStateMonitor
from agent_core.state_summarizer import summarize


def main():
    print("=" * 60)
    print(" Summarizer Live Test — connecting to X-Plane...")
    print("=" * 60)

    monitor = FlightStateMonitor.from_env(xp_host="127.0.0.1", xp_port=49009)
    monitor.start()
    print(
        f"Monitor started (live {monitor.sample_hz:g} Hz, "
        f"persisted {monitor.collection_hz:g} Hz). Waiting for samples...\n"
    )

    print_interval = 3.0
    last_print = 0.0

    try:
        while True:
            now = time.time()
            if now - last_print >= print_interval:
                latest = monitor.get_latest()
                if latest is None:
                    err = monitor.get_last_error()
                    print(f"[waiting] no samples yet{f' ({err})' if err else ''}...")
                    last_print = now
                    time.sleep(1)
                    continue

                win10 = monitor.get_window(10.0)
                if len(win10) >= 4:
                    last_print = now
                    summ = summarize(win10, window_s=10.0)
                    elapsed = latest.timestamp_s - win10[0].timestamp_s if win10 else 0
                    print(f"\n[{latest.timestamp_s:.0f}] ({len(win10)} samples in {elapsed:.0f}s window)")
                    print(summ.token)
                    print("-" * 60)
                else:
                    last_print = now
                    print(f"[warming up] {len(win10)} samples, need 4+ for trend...")

            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        monitor.stop()
        print("Monitor stopped. Bye.")


if __name__ == "__main__":
    main()
