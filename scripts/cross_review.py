"""다른 모델(GPT, codex) 교차 리뷰 실행기 — 저장소 사본 구성 → 비밀값 검사 → codex 읽기 전용 실행.

    python scripts/cross_review.py <작업폴더> design --issue ISSUE.md --alternatives ALT.md
    python scripts/cross_review.py <작업폴더> review --issue ISSUE.md --diff-base origin/development [--crosswalk CW.md]

기본은 사본과 묶음만 만들고 멈춘다 — 무엇이 나가는지(사본 파일 수·미추적 파일·묶음)를 사용자에게 보이고 승인을 받은 뒤
같은 명령에 `--run`을 붙여 실제로 보낸다. 절차는 `devdocs/workflow/dev-flow.md` 3절.

- 작업폴더는 저장소 밖이어야 한다. 사본은 git이 아는 파일(추적 + 무시되지 않은 미추적)뿐이고 `.env*`는 빠진다 —
  리뷰어가 사본 밖을 읽지 않게 `-C`를 사본에 건다.
- 사설 IP는 사본에서 가린다. 비밀값처럼 보이는 줄이 있으면 보내지 않고 멈춘다(위치만 출력하고 값은 출력하지 않는다).
"""

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = ROOT / 'devdocs' / 'workflow' / 'cross-review'
MODEL = 'gpt-6.1-sol'
ROLES = {'design': ['design-verify'], 'review': ['review-correctness', 'review-simplicity', 'review-conventions']}
SECRET = [
    re.compile(
        r'(?i)(passw(or)?d|secret|api[-_]?key|access[-_]?key|token)["\']?\s*[:=]\s*["\'][^"\'\s<>\[\]{}$]{8,}["\']'
    ),
    re.compile(r'://[^\s:@/<>\[\]{}$]+:[^\s@/<>\[\]{}$]+@'),
    re.compile(r'BEGIN [A-Z ]*PRIVATE KEY'),
]
ALLOW = ("SECRET = '/etc/secret-path-xyz'", "'vlm_caption_url', 'https://user:")  # 테스트의 가짜 값
PRIVATE_IP = re.compile(r'\b(10\.\d{1,3}|192\.168|172\.(1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b')


def _git(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.run(['git', *args], cwd=cwd, capture_output=True, text=True, check=True).stdout


def _excluded(rel: str) -> bool:
    return Path(rel).name.startswith('.env')


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        text = src.read_text(encoding='utf-8')
    except UnicodeDecodeError:
        shutil.copy2(src, dst)
        return
    dst.write_text(PRIVATE_IP.sub('<사설 IP>', text), encoding='utf-8')


def export(src: Path, dst: Path) -> list[str]:
    """git이 아는 파일을 dst에 복사하고, 그중 미추적 파일 목록을 돌려준다(승인 때 보여 줄 것)."""
    tracked = set(_git('ls-files', '-z', '--cached', cwd=src).split('\0'))
    known = _git('ls-files', '-z', '--cached', '--others', '--exclude-standard', cwd=src).split('\0')
    untracked = []
    for rel in filter(None, known):
        if _excluded(rel) or not (src / rel).is_file():
            continue
        _copy(src / rel, dst / rel)
        if rel not in tracked:
            untracked.append(rel)
    return sorted(untracked)


def scan(repo: Path, allow: tuple[str, ...] = ()) -> list[str]:
    hits = []
    for path in sorted(p for p in repo.rglob('*') if p.is_file()):
        for lineno, line in enumerate(path.read_text(encoding='utf-8', errors='ignore').splitlines(), 1):
            if any(p.search(line) for p in SECRET) and not any(a in line for a in (*ALLOW, *allow)):
                hits.append(f'{path.relative_to(repo)}:{lineno}')
    return hits


def bundle(role: str, files: list[str], crosswalk: str | None) -> str:
    common = (PROMPTS / 'common.md').read_text(encoding='utf-8')
    body = (PROMPTS / f'{role}.md').read_text(encoding='utf-8')
    material = '\n'.join(f'- `{f}`' for f in files)
    text = f'{common}\n\n---\n\n{body}\n\n---\n\n## 묶음\n\n### 자료 (사본 루트 기준)\n\n{material}\n'
    if role == 'review-conventions' and crosswalk:
        text += '\n### 문서·코드 대조 표 (작성자 초안)\n\n' + Path(crosswalk).read_text(encoding='utf-8')
    return text


def codex_command(repo: Path, out: Path, model: str = MODEL) -> list[str]:
    return [
        'codex', 'exec', '--skip-git-repo-check', '-m', model, '-c', 'model_reasoning_effort="high"',
        '-s', 'read-only', '-C', str(repo), '-o', str(out), '-',
    ]  # fmt: skip


def _materials(a: argparse.Namespace, repo: Path) -> list[str]:
    shutil.copy2(a.issue, repo / 'ISSUE.md')
    files = ['AGENTS.md', 'ISSUE.md']
    if a.mode == 'design' and a.alternatives:
        shutil.copy2(a.alternatives, repo / 'ALTERNATIVES.md')
        files.append('ALTERNATIVES.md')
    if a.mode == 'review':
        (repo / 'changes.diff').write_text(_git('diff', a.diff_base), encoding='utf-8')
        changed = _git('diff', '--name-status', a.diff_base) + _git('ls-files', '--others', '--exclude-standard')
        (repo / 'CHANGED.txt').write_text(changed, encoding='utf-8')
        files += ['CHANGED.txt', 'changes.diff']
    return files


def _run(roles: list[str], bundles: Path, repo: Path, out: Path, model: str) -> int:
    procs = []
    for role in roles:
        with (bundles / f'{role}.md').open() as stdin, (out / f'{role}.log').open('w') as log:
            cmd = codex_command(repo, out / f'{role}.out.md', model)
            procs.append((role, subprocess.Popen(cmd, cwd=repo, stdin=stdin, stdout=log, stderr=subprocess.STDOUT)))
    failed = 0
    for role, proc in procs:
        failed += proc.wait() != 0
        answer = out / f'{role}.out.md'
        lines = answer.read_text(encoding='utf-8').splitlines() if answer.exists() else ['(답 파일 없음)']
        print(f'== {role} (exit {proc.returncode})', *[ln for ln in lines if ln.startswith('FINDING|')], sep='\n')
    return 1 if failed else 0


def _args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('workdir', type=Path)
    ap.add_argument('mode', choices=sorted(ROLES))
    ap.add_argument('--issue', required=True, help='이슈 본문(확정 설계·수용 기준) 파일')
    ap.add_argument('--alternatives', help='design: 택하지 않은 대안의 내용(이유는 빼고)')
    ap.add_argument('--crosswalk', help='review: 문서·코드 대조 표 초안 — review-conventions에만 싣는다')
    ap.add_argument('--diff-base', help='review: 비교 기준 ref')
    ap.add_argument('--allow', nargs='*', default=[], help='스캔 오탐으로 허용할 줄의 부분 문자열(값이 아닌 이름만)')
    ap.add_argument('--model', default=MODEL)
    ap.add_argument('--run', action='store_true', help='승인 뒤에만 — codex에 실제로 보낸다')
    a = ap.parse_args(argv)
    if a.mode == 'review' and not a.diff_base:
        ap.error('review에는 --diff-base가 필요하다')
    if a.workdir.resolve().is_relative_to(ROOT):
        ap.error('작업폴더는 저장소 밖에 둔다')
    return a


def main(argv: list[str] | None = None) -> int:
    a = _args(argv)
    shutil.rmtree(a.workdir, ignore_errors=True)
    repo, bundles, out = a.workdir / 'repo', a.workdir / 'bundles', a.workdir / 'out'
    for d in (repo, bundles, out):
        d.mkdir(parents=True)
    untracked = export(ROOT, repo)
    files = _materials(a, repo)
    if hits := scan(repo, tuple(a.allow)):
        print('비밀값으로 보이는 줄이 있어 보내지 않는다(값은 출력하지 않음):', *hits, sep='\n  ')
        return 2
    for role in ROLES[a.mode]:
        (bundles / f'{role}.md').write_text(bundle(role, files, a.crosswalk), encoding='utf-8')
    count = sum(1 for p in repo.rglob('*') if p.is_file())
    print(f'사본 {count}개 파일 · 비밀값 검사 통과 · 묶음 {bundles}')
    print('미추적 파일(사본에 포함):', *(untracked or ['없음']), sep='\n  ')
    if not a.run:
        print('보내지 않았다 — 사용자 승인 뒤 같은 명령에 --run을 붙인다')
        return 0
    return _run(ROLES[a.mode], bundles, repo, out, a.model)


if __name__ == '__main__':
    sys.exit(main())
