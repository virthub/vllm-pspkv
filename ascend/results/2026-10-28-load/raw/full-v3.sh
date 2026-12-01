set -e
while [[ -n "$(docker ps -q --filter name=pspkv-load-build-v3)" ]]; do sleep 2; done
test -f /root/zhang/pspkv-load-20261028/libpspkv_native_v3.so
bash /root/zhang/pspkv-load-20261028/full-v2.sh

