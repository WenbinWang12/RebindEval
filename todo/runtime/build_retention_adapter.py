"""Build a separate H100X retention helper from the imported OSU helper."""
from pathlib import Path
import hashlib
import json

ROOT = Path('/gemini/user/private/RebindEval-frozen/project')
SOURCE = ROOT / 'scripts/rr_e4f_stage_tools_20261121/e4f_keep_spectra.py'
HERE = Path(__file__).resolve().parent
source = SOURCE.read_text()
text = source.replace('import argparse\n', 'import argparse\nimport errno\nimport hashlib\nimport tempfile\n', 1)
text = text.replace('then the link is\n                removed and DONE is written.', 'then DONE is written; the retained weights remain until verified packaging.')
text = text.replace('hard-link the final-step weights file', 'retain the final-step weights file (verified copy fallback when hard links are unavailable)')
helper = '''

class RetentionFailure(RuntimeError):
    """Fatal preservation failure; the launch supervisor must stop new cells."""


def digest_stream(stream):
    stream.seek(0)
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(8 << 20), b""):
        h.update(block)
    return h.hexdigest()


def copy_stream(source, target):
    for block in iter(lambda: source.read(8 << 20), b""):
        target.write(block)


def preserve(source, destination):
    """Publish complete stable bytes atomically. Never overwrite retained weights.

    Open source before copying so an evaluator unlink cannot interrupt an active
    copy. Re-read that same descriptor and destination to detect corruption or
    mutation. Temporary files stay beside the destination and are never read by
    the spectra daemon. The daemon lock serializes publishers for this host.
    """
    source, destination = Path(source), Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + destination.name + '.', suffix='.copying', dir=destination.parent)
    os.close(fd)
    tmp = Path(temporary)
    tmp.unlink()
    method = 'hard-link'
    try:
        with source.open('rb') as src:
            before = os.fstat(src.fileno())
            try:
                os.link(source, tmp)
            except OSError as exc:
                # The evaluator may unlink the path after source.open(). The
                # open descriptor still owns the bytes and is safe to copy.
                if exc.errno not in (errno.EPERM, errno.EXDEV, errno.EOPNOTSUPP, errno.ENOSYS, errno.ENOENT):
                    raise
                method = 'verified-copy'
                with tmp.open('xb') as dst:
                    copy_stream(src, dst)
                    dst.flush()
                    os.fsync(dst.fileno())
            expected = digest_stream(src)
            after = os.fstat(src.fileno())
            with tmp.open('rb') as check:
                actual = digest_stream(check)
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RetentionFailure('Source changed while preserving: ' + str(source))
            if tmp.stat().st_size != before.st_size or actual != expected:
                raise RetentionFailure('Retained copy size/SHA256 mismatch: ' + str(source))
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(destination)
            os.replace(tmp, destination)
        return {'method': method, 'bytes': before.st_size, 'sha256': expected,
                'source': str(source), 'destination': str(destination), 'time': time.time()}
    finally:
        if tmp.exists():
            tmp.unlink()


def fatal(root, mode, error):
    """Persistent stop signal, distinct from campaign or chain FAILED markers."""
    path = root / 'reports/RR_E4F_20261121/RETENTION_H100X.FAILED.json'
    record = {'status': 'failed', 'mode': mode, 'time': time.time(),
              'error': str(error), 'pid': os.getpid(), 'host': HOST}
    try:
        with path.open('x') as stream:
            json.dump(record, stream, indent=2)
            stream.write('\\n')
    except FileExistsError:
        pass
    log(root, mode, 'FATAL: ' + str(error))
    raise SystemExit(1)
'''
text = text.replace('\ndef keep_round(root):', helper + '\n\ndef keep_round(root):', 1)
start = text.index('            try:\n                if source_w.is_file():')
end = text.index('\n\n\ndef card(', start)
text = text[:start] + '''            failures = p['keep'] / 'KEEP_FAILURES'
            attempts = int(failures.read_text()) if failures.exists() else 0
            if attempts >= 2:
                raise RetentionFailure(f"{cell['id']}: retention already failed twice")
            try:
                if source_w.is_file():
                    receipt = preserve(source_w, p['kept_w'])
                elif source_c.is_file():
                    receipt = preserve(source_c, p['kept_c'])
                else:
                    raise RetentionFailure(f"MISSED {p['tag']} {cell['id']}: no final weights/checkpoint left")
                (p['keep'] / 'KEEP_RECEIPT.json').write_text(json.dumps(receipt, indent=2) + "\\n")
                log(root, "keep", f"{p['tag']} {cell['id']}: {receipt['method']} {receipt['bytes']} bytes sha256={receipt['sha256']}")
            except RetentionFailure:
                raise
            except Exception as exc:
                attempts += 1
                failures.write_text(str(attempts))
                log(root, "keep", f"FAILED {cell['id']} (attempt {attempts}): {type(exc).__name__}: {exc}")
                if attempts >= 2:
                    raise RetentionFailure(f"{cell['id']}: retention failed twice: {exc}") from exc
''' + text[end:]
text = text.replace('if fails.exists() and int(fails.read_text()) >= 3:\n                continue', 'if fails.exists() and int(fails.read_text()) >= 2:\n                raise RetentionFailure(f"{cell[\'id\']}: spectra/export already failed twice")')
text = text.replace('            state = torch.load(p["kept_w"] if kind == "weights" else p["kept_c"], map_location="cpu", weights_only=False)\n', '')
text = text.replace('            try:\n                assert state["step"]', '            try:\n                state = torch.load(p["kept_w"] if kind == "weights" else p["kept_c"], map_location="cpu", weights_only=False)\n                assert state["step"]')
text = text.replace('                continue\n            for f in (p["kept_w"], p["kept_c"]):\n                if f.exists():\n                    f.unlink()\n', '                if n >= 2:\n                    raise RetentionFailure(f"{label}: spectra/export failed twice: {exc}") from exc\n                continue\n            # Retained weights stay until the operator verifies packaging/off-host copy.\n')
text = text.replace('    log(root, a.mode, f"started (pid {os.getpid()})")', '    stop = root / "reports/RR_E4F_20261121/RETENTION_H100X.FAILED.json"\n    if stop.exists():\n        sys.exit(f"Retention stop marker exists: {stop}")\n    log(root, a.mode, f"started (pid {os.getpid()})")')
text = text.replace('        except Exception as exc:\n            log(root, a.mode, f"round error: {type(exc).__name__}: {exc}")', '        except Exception as exc:\n            fatal(root, a.mode, exc)')
text = text.replace('    while True:\n        try:\n            keep_round', '    while True:\n        if stop.exists():\n            sys.exit(f"Retention stop marker exists: {stop}")\n        try:\n            keep_round')
text = text.replace('    lock = open(f"/tmp/e4f_keep_spectra_{a.mode}.lock", "a")', '    lock_dir = Path("/gemini/user/private/RebindEval-runtime-locks")\n    lock_dir.mkdir(parents=True, exist_ok=True)\n    lock = open(lock_dir / f"e4f_keep_spectra_{a.mode}.lock", "a")')
compile(text, '<retention adapter>', 'exec')
out = HERE / 'e4f_keep_spectra_h100x.py'
out.write_text(text)
provenance = {'source_path': str(SOURCE), 'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              'derived_path': str(out.relative_to(HERE.parent.parent)), 'derived_sha256': hashlib.sha256(out.read_bytes()).hexdigest(),
              'source_modified': False, 'frozen_trainer_evaluator_modified': False,
              'changes': ['Atomic verified copy fallback when hard links are unsupported',
                          'Copy from the open descriptor if evaluator unlink races with the hard-link attempt',
                          'Retain weights after spectra until packaging/off-host-copy verification',
                          'Two-attempt failure ceiling and persistent fatal marker',
                          'torch.load included in counted spectra attempt',
                          'Shared keep/work locks use persistent RebindEval-runtime-locks rather than unavailable /tmp'],
              'spectra_function_path': str(ROOT / 'scripts/rr_vartrace_passes_stage_tools_20261121/vtp_keep_export_spectra.py')}
provenance['spectra_function_file_sha256'] = hashlib.sha256(Path(provenance['spectra_function_path']).read_bytes()).hexdigest()
(HERE / 'RETENTION_PROVENANCE.json').write_text(json.dumps(provenance, indent=2) + '\n')
print(json.dumps(provenance, indent=2))
