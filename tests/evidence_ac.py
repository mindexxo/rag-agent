"""수용 기준(AC) 증거 — 이슈 본문의 `## 수용 기준` 줄마다 이어진 테스트가 JUnit 리포트에서 어떻게 끝났는지 표로 낸다.

AC 줄 형식: `- [ ] AC-1 문장 → ` 뒤에 백틱으로 감싼 `파일::테스트` 또는 `파일`을 ` · `로 잇거나, `→ 수동`.
파일만 적으면 그 파일에 정의된 테스트가 빠짐없이 돌았어야 통과다(`-k`로 일부만 돌린 리포트를 거른다).
매개변수 케이스(`test_y[a]`)는 같은 테스트로 묶고 가장 나쁜 결과를 쓴다.
이슈는 원격이 GitHub면 `gh`, 아니면 `glab`으로 읽는다.
"""

import ast
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

PASSED, NOT_RUN, MISSING, FAILED, MANUAL = '통과', '미실행', '없음', '**실패**', '수동'
SEVERITY = [PASSED, NOT_RUN, MISSING, FAILED]  # 뒤에 있을수록 나쁘다
AC_LINE = re.compile(r'^\s*- \[[ xX]\]\s+(AC-\d+)\s+(.*)$')
TOKEN = re.compile(r'`([^`]+)`')


def worst(results: list[str]) -> str:
    return max(results, key=SEVERITY.index) if results else NOT_RUN


def case_key(case: ET.Element, file: str) -> str:
    """JUnit 케이스 → `파일::[클래스::]이름` (매개변수 꼬리는 뗀다)."""
    module = file.removesuffix('.py').replace('/', '.')
    classes = (case.get('classname') or '').removeprefix(module).strip('.')
    name = (case.get('name') or '').split('[', 1)[0]
    return f'{file}::{classes.replace(".", "::") + "::" if classes else ""}{name}'


def declared(root: Path, file: str) -> set[str]:
    """그 파일에 정의된 테스트 — `파일::test_x`·`파일::TestY::test_x`."""
    path = root / file
    if not path.is_file():
        return set()
    names: set[str] = set()
    for node in ast.parse(path.read_text(encoding='utf-8')).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith('test_'):
            names.add(f'{file}::{node.name}')
        elif isinstance(node, ast.ClassDef) and node.name.startswith('Test'):
            names |= {
                f'{file}::{node.name}::{m.name}'
                for m in node.body
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name.startswith('test_')
            }
    return names


def judge_token(token: str, index: dict[str, str], root: Path) -> str:
    file, _, name = token.partition('::')
    defined = declared(root, file)
    if name:
        if f'{file}::{name}' not in defined:
            return MISSING
        return index.get(token, NOT_RUN)
    if not defined:
        return MISSING
    return worst([index.get(t, NOT_RUN) for t in sorted(defined)])


def judge(line: str, index: dict[str, str], root: Path) -> tuple[str, str, str]:
    """AC 한 줄 → (AC 번호, 이어진 테스트 표기, 결과)."""
    m = AC_LINE.match(line)
    if not m:
        return line.strip()[:40].replace('|', '/'), '형식 오류 — `- [ ] AC-n 문장 → …`', MISSING
    _, arrow, mapping = m.group(2).rpartition('→')
    tokens = TOKEN.findall(mapping) if arrow else []
    if tokens:
        return m.group(1), ' · '.join(f'`{t}`' for t in tokens), worst([judge_token(t, index, root) for t in tokens])
    if arrow and '수동' in mapping:
        return m.group(1), '—', MANUAL
    return m.group(1), '—', MISSING


def acceptance_lines(body: str) -> list[str]:
    """`## 수용 기준` 절의 체크박스 줄 — 다음 `## ` 제목에서 끝난다."""
    m = re.search(r'^## 수용 기준\s*$(.*?)(?=^## |\Z)', body, re.M | re.S)
    if not m:
        return []
    return [ln for ln in m.group(1).splitlines() if ln.lstrip().startswith('- [')]


def issue_body(number: int, root: Path) -> str | None:
    """원격이 GitHub면 gh, 아니면 glab. 못 읽으면 None."""
    remote = subprocess.run(['git', 'remote', 'get-url', 'origin'], cwd=root, capture_output=True, text=True).stdout
    if 'github.com' in remote:
        cmd, field = ['gh', 'issue', 'view', str(number), '--json', 'body'], 'body'
    else:
        cmd, field = ['glab', 'api', f'projects/:id/issues/{number}'], 'description'
    try:
        out = subprocess.run(cmd, cwd=root, capture_output=True, text=True, check=True).stdout
        return json.loads(out)[field] or ''
    except OSError, subprocess.CalledProcessError, ValueError, KeyError:
        return None


def render(lines: list[str], index: dict[str, str], root: Path) -> tuple[str, bool]:
    """(마크다운, 증명 안 된 AC가 있는가)."""
    if not lines:
        return '`## 수용 기준` 절이나 AC 줄을 못 찾음 — 이슈 본문에 `- [ ] AC-n 문장 → …`을 적는다', True
    out = ['| AC | 테스트 | 결과 |', '|---|---|---|']
    unproven = False
    for ac, tests, result in (judge(line, index, root) for line in lines):
        out.append(f'| {ac} | {tests} | {result} |')
        unproven = unproven or result in (MISSING, NOT_RUN, FAILED)
    return '\n'.join(out), unproven
