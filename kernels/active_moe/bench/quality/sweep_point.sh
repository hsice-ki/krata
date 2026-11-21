#!/bin/sh
# usage: sweep_point.sh LABEL "<variant engine args>" [ENV=VAL ...]   (run from the bench/ parent: kernels/active_moe)
# One point of the slot sweep, three managed steps, all on node 0 with the engine ENGINE (default: the gpu-weights build):
#   1. paired.py A-B-A, decode only (A = STRATA_Q36_FREE_PACKED=1 --expert-vram 0, B = the point), counters via slot_point.py
#   2. one managed start, one request of max_tokens 1: the prompt's share of the counters (decode share = step 1 minus this)
#   3. one managed start, prefill only (1 run, no warm-up)
# Output in $O/<LABEL>/ : report.json (pair), prompt.json, prefill.json. Progress rows are added by paired.py (--log).
L=$1; ARGS=$2; shift 2
O=${O:-$HOME/krata-work/slots-quality/out}/$L; mkdir -p "$O"
ENGINE=${ENGINE:-$HOME/krata-work/gpu-weights/bin/strata-B-v2}
S=strata/gpu-weights/run/serve.sh
BS=bench/quality/slot_point.py
EV="STRATA_Q36_FREE_PACKED=1 $*"
python3 bench/paired.py --baseline "env STRATA_Q36_FREE_PACKED=1 sh $S $O A $ENGINE 8310 --mtp 1 --expert-vram 0" \
  --variant "env $EV sh $S $O B $ENGINE 8310 --mtp 1 $ARGS" --ready-url http://127.0.0.1:8310/v1/models \
  --label-a "slots ref (expert-vram 0)" --label-b "slots $L" --decode-only --bench-script $BS --outdir "$O" --log --commit "gpu-weights+slots" > "$O/paired.txt" 2>&1; tail -6 "$O/paired.txt"
python3 bench/managed.py --gpu 0 --timeout 300 --lock-wait 300 --server "env $EV sh $S $O P $ENGINE 8310 --mtp 1 $ARGS" \
  --ready-url http://127.0.0.1:8310/v1/models -- python3 $BS http://127.0.0.1:8310 P --prompt-only --out "$O/prompt.json" > /dev/null 2>&1
python3 bench/managed.py --gpu 0 --timeout 300 --lock-wait 300 --server "env $EV sh $S $O F $ENGINE 8310 --mtp 1 $ARGS" \
  --ready-url http://127.0.0.1:8310/v1/models -- python3 $BS http://127.0.0.1:8310 F --runs 1 --no-warmup --prefill-only --out "$O/prefill.json" > /dev/null 2>&1
python3 -c "import json,sys;r=json.load(open('$O/report.json'));print(json.dumps(r['metrics']['decode_tok_s']), r['reliable'], r['reasons'])"
for f in prompt prefill; do cat "$O/$f.json" | python3 -c "import json,sys;d=json.load(sys.stdin);print('$f',{k:v for k,v in d.items() if k in ('prefill_tok_s','vram_free_mib','gpu_entries','cpu_entries','hit_pct','slot_replacements')})"; done
