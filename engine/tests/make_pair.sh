set -e
# in the container: /root54 = repo root pieces, /out54 = tiny/
for x in 8 16; do
  python3 /tests/make_tiny_checkpoint.py --root /root54 --out /out54/v2_e$x --experts $x
  python3 /tests/make_tiny_checkpoint.py --root /root54 --out /out54/v2_e${x}_bf16 --experts $x --bf16
done
