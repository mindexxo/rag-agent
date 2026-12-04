"""교차 리뷰 실행기(`scripts/cross_review.py`) — 외부 모델에 나가는 사본·묶음·명령이 약속대로인가."""

import importlib.util
import subprocess
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location('cross_review', ROOT / 'scripts' / 'cross_review.py')
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cr = _load()


def _repo(tmp_path: Path) -> Path:
    src = tmp_path / 'src'
    (src / 'ignored').mkdir(parents=True)
    files = {
        '.gitignore': 'ignored/\n.env\n',
        '.env': 'X=1\n',
        '.env.dev': 'X=2\n',
        'a.py': 'HOST = "10.1.2.3"\n',
        'new.py': 'x = 1\n',
        'ignored/gold.jsonl': '{}\n',
    }
    for rel, text in files.items():
        (src / rel).write_text(text, encoding='utf-8')
    subprocess.run(['git', 'init', '-q'], cwd=src, check=True)
    subprocess.run(['git', 'add', '.gitignore', '.env.dev', 'a.py'], cwd=src, check=True)
    return src


def test_사본은_git이_아는_파일뿐이고_env와_사설_IP는_빠진다(tmp_path: Path) -> None:
    dst = tmp_path / 'dst'
    untracked = cr.export(_repo(tmp_path), dst)
    copied = sorted(str(p.relative_to(dst)) for p in dst.rglob('*') if p.is_file())
    assert copied == ['.gitignore', 'a.py', 'new.py']
    assert untracked == ['new.py']
    assert (dst / 'a.py').read_text(encoding='utf-8') == 'HOST = "<사설 IP>"\n'


@pytest.mark.parametrize(
    'line',
    [  # 소스 줄 자체가 실제 저장소 검사에 걸리지 않게 이어 붙여 만든다
        "api_key = '" + "abcd1234efgh'",
        'DATABASE_URL=postgresql://kms:' + 's3cr3t@db/kms',
        '-----BEGIN RSA ' + 'PRIVATE KEY-----',
        '"token": ' + '"abcdefgh12345678"',
    ],
)
def test_비밀값처럼_보이는_줄은_위치만_잡는다(tmp_path: Path, line: str) -> None:
    (tmp_path / 'x.py').write_text(f'ok = 1\n{line}\n', encoding='utf-8')
    assert cr.scan(tmp_path) == ['x.py:2']


@pytest.mark.parametrize(
    'line',
    [
        "llm_api_key: str = ''",
        'DATABASE_URL=postgresql://kms:[PASSWORD]@db/kms',
        "token = '${TOKEN}'",
        "SECRET = '/etc/secret-path-xyz'",
    ],
)
def test_이름_자리표시_허용된_가짜_값은_통과한다(tmp_path: Path, line: str) -> None:
    (tmp_path / 'x.py').write_text(line + '\n', encoding='utf-8')
    assert cr.scan(tmp_path) == []


def test_codex는_읽기_전용으로만_부른다(tmp_path: Path) -> None:
    cmd = cr.codex_command(tmp_path / 'repo', tmp_path / 'a.out.md')
    assert cmd[:2] == ['codex', 'exec']
    assert cmd[cmd.index('-s') + 1] == 'read-only'
    assert cmd[cmd.index('-C') + 1] == str(tmp_path / 'repo')
    joined = ' '.join(cmd)
    assert not any(w in joined for w in ('workspace-write', 'danger-full-access', '--dangerously', '--full-auto'))


def test_묶음은_공통_규칙과_역할_프롬프트에_자료를_붙이고_대조_표는_규약_리뷰에만(tmp_path: Path) -> None:
    table = tmp_path / 'cw.md'
    table.write_text('| 영역 | 판정 |\n', encoding='utf-8')
    common = (cr.PROMPTS / 'common.md').read_text(encoding='utf-8')
    for role in cr.ROLES['review']:
        text = cr.bundle(role, ['ISSUE.md', 'changes.diff'], str(table))
        assert text.startswith(common)
        assert (cr.PROMPTS / f'{role}.md').read_text(encoding='utf-8') in text
        assert '- `changes.diff`' in text
        assert ('| 영역 | 판정 |' in text) == (role == 'review-conventions')


def test_역할_프롬프트가_모두_있다() -> None:
    roles = {r for rs in cr.ROLES.values() for r in rs}
    assert {p.stem for p in cr.PROMPTS.glob('*.md')} == roles | {'common'}


def test_보내기는_run을_붙여야만_하고_작업폴더는_저장소_밖이다(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    issue = tmp_path / 'issue.md'
    issue.write_text('# 이슈\n', encoding='utf-8')
    sent = []
    monkeypatch.setattr(cr, '_run', lambda *a: sent.append(a) or 0)
    assert cr.main([str(tmp_path / 'w'), 'design', '--issue', str(issue)]) == 0
    assert sent == []
    assert (tmp_path / 'w' / 'bundles' / 'design-verify.md').is_file()
    assert not any(p.name.startswith('.env') for p in (tmp_path / 'w' / 'repo').rglob('*'))
    with pytest.raises(SystemExit):
        cr.main([str(ROOT / 'tmp-cr'), 'design', '--issue', str(issue)])
