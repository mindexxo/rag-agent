"""불변식 대장(devdocs/invariants.md)이 낡지 않았는지 — 강제 칸의 테스트가 실제로 정의돼 있고, ID가 겹치지 않고, 정의점 파일이 있다.
기준선 이후 행은 문장 규칙(수준 표현·길이·강제 테스트)도 지킨다 — 기준선과 규칙의 정본은 대장의 머리말이다.

대장의 가치는 "규칙 ↔ 강제 테스트" 연결이다. 테스트가 이름을 바꾸거나 지워지면 연결이 조용히 끊기므로 여기서 잡는다.
이름이 있다고 의미가 맞는 것은 아니다 — 의미는 등록할 때 사람이(리뷰가) 본다. 이 검사는 존재만 본다.
"""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / 'devdocs' / 'invariants.md'
TEST_REF = re.compile(r'`(tests/[\w/]+\.py)::([^`\s]+)`')
ROW = re.compile(r'^\| (INV-\d+) \| [^|\n]+ \| `([^`]+)` \| ([^|\n]*) \|', re.M)
FRAGMENT = re.compile(r'^`tests/[\w/]+\.py::[^`\s]+`$')
SENTENCE_ROW = re.compile(r'^\| (INV-\d+) \| ([^|\n]+) \| `[^`]+` \| ([^|\n]*) \|', re.M)
BASELINE = re.compile(r'문장 규칙은 `INV-(\d+)`부터')
LEVEL = re.compile(r'반드시|절대|않는다|금지|뿐|(?<=[가-힣])(?<![지다])만(?![가-힣])')
MAX_SENTENCE = 300


def _defined(path: Path) -> set[str]:
    """그 파일에 정의된 테스트 경로 — 'test_x'와 'TestY::test_x'."""
    names: set[str] = set()
    for node in ast.parse(path.read_text(encoding='utf-8')).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith('test_'):
            names.add(node.name)
        elif isinstance(node, ast.ClassDef) and node.name.startswith('Test'):
            names |= {
                f'{node.name}::{m.name}'
                for m in node.body
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name.startswith('test_')
            }
    return names


def _rows() -> list[tuple[str, str, str]]:
    text = REGISTRY.read_text(encoding='utf-8')
    rows = ROW.findall(text)
    lines = len(re.findall(r'^\| INV-', text, re.M))
    assert rows and len(rows) == lines, (
        f'INV 행 {lines}개 중 {len(rows)}개만 파싱됐다 — 칸 안의 |·정의점 형식을 확인하라'
    )
    return rows


def test_강제_칸의_테스트가_실제로_있다():
    cache: dict[str, set[str]] = {}
    missing = []
    for inv, _, enforced in _rows():
        for file, name in TEST_REF.findall(enforced):
            path = ROOT / file
            if not path.is_file():
                missing.append(f'{inv}: {file} 없음')
                continue
            if name not in cache.setdefault(file, _defined(path)):
                missing.append(f'{inv}: {file}::{name}')
    assert not missing, f'devdocs/invariants.md가 가리키는 테스트가 없다(이름 변경·삭제?): {missing}'


def test_ID는_겹치지_않고_정의점_파일이_있다():
    rows = _rows()
    ids = [inv for inv, _, _ in rows]
    assert len(ids) == len(set(ids)), [i for i in ids if ids.count(i) > 1]
    gone = [f'{inv}: {where}' for inv, where, _ in rows if not (ROOT / where).exists()]
    assert not gone, f'정의점 파일이 없다: {gone}'


def test_강제_칸은_테스트_목록이거나_대시다():
    """'`a` · `b` (부분)' 꼴 — 조각마다 형식을 본다(유효한 참조 하나에 오타 난 참조가 섞여 조용히 빠지지 않게)."""
    bad = []
    for inv, _, enforced in _rows():
        body = enforced.strip().removesuffix('(부분)').strip()
        if body == '—':
            continue
        bad += [f'{inv}: {frag}' for frag in body.split(' · ') if not FRAGMENT.match(frag.strip())]
    assert not bad, f'강제 칸은 `tests/…::이름`을 \' · \'로 잇거나 — 여야 한다: {bad}'


def _baseline(text: str) -> int:
    m = BASELINE.search(text)
    assert m, '대장 머리말에 "문장 규칙은 `INV-n`부터" 줄이 없다'
    return int(m.group(1))


def _sentence_violations(rows: list[tuple[str, str, str]], baseline: int) -> list[str]:
    bad = []
    for inv, sentence, enforced in rows:
        if int(inv.removeprefix('INV-')) < baseline:
            continue
        sentence = sentence.strip()
        if not LEVEL.search(sentence.replace('*', '')):
            bad.append(f'{inv} — 수준 표현이 없다')
        if len(sentence) > MAX_SENTENCE:
            bad.append(f'{inv} — {len(sentence)}자')
        if not TEST_REF.search(enforced):
            bad.append(f'{inv} — 강제 칸에 테스트가 없다')
    return bad


def test_기준선_이후_항목은_문장_규칙을_지킨다():
    text = REGISTRY.read_text(encoding='utf-8')
    baseline = _baseline(text)
    rows = SENTENCE_ROW.findall(text)
    assert any(int(inv.removeprefix('INV-')) >= baseline for inv, _, _ in rows), (
        '기준선 이후 행이 없다 — 규칙이 아무것도 검사하지 않는다'
    )
    bad = _sentence_violations(rows, baseline)
    assert not bad, (
        f'문장 규칙 위반 — 수준 표현(반드시·절대·않는다·금지·만·뿐) 하나 이상, {MAX_SENTENCE}자 이하'
        f'(넘치면 항목을 나누거나 설명을 비고로), 강제 칸에는 테스트: {bad}'
    )


def test_문장_린트는_위반_행을_잡고_바른_행은_통과시킨다():
    ok = '`tests/test_invariants_registry.py::test_가짜`'
    good = [
        ('INV-900', '주문은 **반드시** 한 번만 나간다', ok),
        ('INV-901', '승인으로만 한다', ok),
        ('INV-902', '이것뿐이다', ok),
        ('INV-903', '쓰기는 금지', ok),
        ('INV-904', '가' * (MAX_SENTENCE - 3) + ' 절대', ok),
        ('INV-899', '기준선 앞은 보지 않는 평서문이다', '—'),
    ]
    assert _sentence_violations(good, 900) == []
    loose = [
        ('INV-920', '수준 표현이 없는 평서문이다', ok),
        ('INV-921', '길이는 반드시 지킨다 ' + '가' * MAX_SENTENCE, ok),
        ('INV-922', '강제 수단은 반드시 있다', '—'),
        ('INV-923', '테스트가 아닌 것만 적으면 안 된다, 절대', '`pyproject.toml`'),
        ('INV-924', '한 번 나가지만 때에 따라 다르다', ok),
        ('INV-925', '다만 예외가 있다', ok),
    ]
    assert len(_sentence_violations(loose, 900)) == 6
