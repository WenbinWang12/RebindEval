"""Derive the H100X chain without editing imported campaign machinery."""
from pathlib import Path
import hashlib
import json

ROOT = Path('/gemini/user/private/RebindEval-frozen/project')
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / 'scripts/rr_e4f_stage_tools_20261121/e4f_chain.sh'
SOURCE_SHA256 = '1a37d57e1fa28fee151ae2c04bfee42cbffbd7944293a4b8156b10fe86ea252c'
source_bytes = SOURCE.read_bytes()
if hashlib.sha256(source_bytes).hexdigest() != SOURCE_SHA256:
    raise ValueError('Imported chain source differs; inspect before deriving')
text = source_bytes.decode()
text = text.replace('echo "$R/scripts/rr_e4f_$1_20261121"',
                    'echo "$R/scripts/rr_e4f_$1_h100x_20261127"', 1)
text = text.replace('rm -f "$E/chain_${NAME}.FAILED" "$E/chain_${NAME}.DONE"', '''for failed_marker in "$E"/*.FAILED; do
  [ -e "$failed_marker" ] || continue
  log "CHAIN REFUSED: existing failure marker $failed_marker; inspect without clearing"
  exit 1
done
if [ -e "$E/chain_${NAME}.DONE" ]; then
  log "CHAIN REFUSED: existing DONE marker; inspect completion before restarting"
  exit 1
fi''', 1)
start = text.index('prune_once() {')
end = text.index('\nrun_driver() {', start)
text = text[:start] + '''prune_once() {
  # Keep checkpoints even after scoring. The keep daemon can miss the final
  # evaluator unlink while copying another cell, and needs checkpoint-final.pt.
  # Manual cleanup is allowed only after full acceptance and a verified package
  # copied off-host; no launch-chain path deletes these files automatically.
  log "checkpoint cleanup deferred until verified packaging/off-host copy: $1"
}

''' + text[end:]
text = text.replace('''  ( exec 9>&-; while :; do sleep 240; prune_once "$c" "$report/RETENTION.jsonl"; done ) &
  pruner=$!
''', '')
text = text.replace('  kill "$pruner" 2> /dev/null; wait "$pruner" 2> /dev/null\n', '')
text = text.replace('''# never uses a GPU that holds another process. While a campaign runs, the three training checkpoints of every
# completed cell are deleted (the final-step weights are kept by e4f_keep_spectra.py before the evaluator deletes
# them). Any failure stops the chain. Registered CAMPAIGN.json files are never rewritten.
''', '''# never uses a GPU that holds another process. All training checkpoints remain through full acceptance,
# packaging and verified off-host copy. Final weights are separately retained for spectra and packaging.
# Any failure stops the chain. Registered CAMPAIGN.json files are never rewritten.
''')
out = HERE / 'e4f_chain_h100x.sh'
out.write_text(text)
provenance_path = HERE / 'HOST_RUNTIME_PROVENANCE.json'
provenance = json.loads(provenance_path.read_text())
record = next(row for row in provenance['changes'] if row['source'] == str(SOURCE))
record.update(derived=str(out), derived_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
              change='Select separately versioned task code directories; disable automatic checkpoint deletion until full acceptance, packaging and verified off-host copy; refuse existing failure or own DONE markers without clearing; imported chain unmodified.')
provenance_path.write_text(json.dumps(provenance, indent=2) + '\n')
print(json.dumps(record, indent=2))
