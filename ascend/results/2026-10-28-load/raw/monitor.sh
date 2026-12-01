R=/root/zhang/pspkv-load-20261028
task_pid=$(cat "$R/full-v3.pid")
while kill -0 "$task_pid" 2>/dev/null; do
  read -r sample_uptime sample_idle < /proc/uptime
  printf 'UTC %s UPTIME %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$sample_uptime"
  npu-smi info -t usages -i 4 -c 0
  sleep 1
done

