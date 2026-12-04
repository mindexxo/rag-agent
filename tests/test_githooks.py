"""git 훅(`scripts/githooks/`) 동작 검사 — 임시 저장소와 bare 원격에서 실제 commit·push로 막히는지 본다.

훅은 사람·도구 모두에 걸리는 층이고, `.claude/settings.json` deny는 Claude 명령 문자열에만 걸린다. 훅은
`core.hooksPath`가 설정돼 있지 않으면 조용히 돌지 않으므로 로컬 클론의 설정도 여기서 단언한다.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HOOKS_PATH = 'scripts/githooks'
HOOKS = ROOT / HOOKS_PATH
COMMIT_MSG = HOOKS / 'commit-msg'
PRE_PUSH = HOOKS / 'pre-push'
GIT_ENV = {**os.environ, 'GIT_CONFIG_GLOBAL': os.devnull, 'GIT_CONFIG_NOSYSTEM': '1'}

pytestmark = pytest.mark.skipif(shutil.which('git') is None or shutil.which('sh') is None, reason='git·sh 필요')


def _commit_msg_ok(tmp_path: Path, message: str, env: dict[str, str] | None = None) -> bool:
    msg = tmp_path / 'msg'
    msg.write_bytes(message.encode())
    return subprocess.run([str(COMMIT_MSG), str(msg)], capture_output=True, env=env or GIT_ENV).returncode == 0


@pytest.mark.parametrize(
    'message',
    [
        'feat: 푸시 가드 추가\n',
        'fix: 가드 수정 (#8)\n',
        'fix: 가드 수정 (이슈 #8)\n',
        '# 주석\r\n\r\nupdate: 설정 정리\r\n',
        "Merge branch 'x' into 'development'\n",
        'Revert "fix: 수정"\n',
        'fixup! fix: 수정\n',
    ],
)
def test_commit_msg_통과(tmp_path: Path, message: str) -> None:
    assert _commit_msg_ok(tmp_path, message)


@pytest.mark.parametrize(
    'message',
    [
        'chore: 허용 밖 접두\n',
        'fix(#1): 괄호 범위\n',
        'fix:붙여 씀\n',
        'feat: add guard\n',
        'fix: Foo (이슈 #8)\n',
        'feat: english\n\n한글 본문\n',
        '보안: 한국어 접두\n',
    ],
)
def test_commit_msg_차단(tmp_path: Path, message: str) -> None:
    assert not _commit_msg_ok(tmp_path, message)


def test_commit_msg는_바깥_로캘과_무관하다(tmp_path: Path) -> None:
    for locale in ('C', 'en_US.UTF-8', 'ko_KR.UTF-8'):
        env = {**GIT_ENV, 'LC_ALL': locale, 'LANG': locale}
        assert _commit_msg_ok(tmp_path, 'test: 훅 검사\n', env)
        assert not _commit_msg_ok(tmp_path, 'test: hook\n', env)


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, env=GIT_ENV)


@pytest.fixture
def repo(tmp_path: Path) -> tuple[Path, Path]:
    work, remote = tmp_path / 'repo', tmp_path / 'remote.git'
    subprocess.run(['git', 'init', '-q', '--bare', str(remote)], check=True, env=GIT_ENV)
    subprocess.run(['git', 'init', '-q', str(work)], check=True, env=GIT_ENV)
    for args in (
        ('symbolic-ref', 'HEAD', 'refs/heads/main'),
        ('config', 'user.name', 'test'),
        ('config', 'user.email', 'test@example.invalid'),
        ('config', 'commit.gpgsign', 'false'),
        ('remote', 'add', 'origin', str(remote)),
        ('commit', '-q', '--allow-empty', '-m', 'feat: 시드'),
        ('push', '-q', 'origin', 'main:main', 'main:development'),
        ('config', 'core.hooksPath', str(HOOKS)),
        ('checkout', '-q', '-b', 'chore/issue-1-x'),
    ):
        assert _git(work, *args).returncode == 0, args
    return work, remote


def test_hooksPath가_걸리면_형식_위반_커밋이_막힌다(repo: tuple[Path, Path]) -> None:
    work, _ = repo
    assert _git(work, 'commit', '-q', '--allow-empty', '-m', 'bad').returncode != 0
    assert _git(work, 'commit', '-q', '--allow-empty', '-m', 'fix: 변경').returncode == 0


def test_보호_브랜치_push는_막히고_작업_브랜치는_통과한다(repo: tuple[Path, Path]) -> None:
    work, remote = repo
    seed = {b: _git(remote, 'rev-parse', b).stdout for b in ('main', 'development')}
    assert _git(work, 'commit', '-q', '--allow-empty', '-m', 'fix: 변경').returncode == 0
    assert _git(work, 'push', '-q', '-u', 'origin', 'chore/issue-1-x').returncode == 0
    for target in ('HEAD:development', 'HEAD:refs/heads/main', '--delete development'):
        assert _git(work, 'push', '-q', 'origin', *target.split()).returncode != 0, target
    _git(work, 'branch', '-f', 'development', 'HEAD')
    assert _git(work, 'push', '-q', '--mirror', 'origin').returncode != 0
    assert {b: _git(remote, 'rev-parse', b).stdout for b in seed} == seed


def test_훅_파일은_LF이고_인덱스에_실행_비트가_있다() -> None:
    for hook in (COMMIT_MSG, PRE_PUSH):
        assert b'\r' not in hook.read_bytes(), f'{hook.name}에 CR이 있다 — .gitattributes의 LF 규칙 확인'
        staged = subprocess.run(
            ['git', 'ls-files', '-s', '--', str(hook)], cwd=ROOT, capture_output=True, text=True
        ).stdout
        if staged:
            assert staged.startswith('100755'), f'git update-index --chmod=+x {HOOKS_PATH}/{hook.name}'


@pytest.mark.skipif(not (ROOT / '.git').exists(), reason='git 클론이 아님')
def test_로컬_클론은_hooksPath가_걸려_있다() -> None:
    configured = subprocess.run(
        ['git', 'config', '--get', 'core.hooksPath'], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    assert configured == HOOKS_PATH, f'훅이 조용히 안 돈다 — 한 번만: git config core.hooksPath {HOOKS_PATH}'
