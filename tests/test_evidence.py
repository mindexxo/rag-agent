"""테스트 증거 스크립트(tests/evidence.py) — 합성 JUnit 리포트로 집계·사유·오래된 리포트 경고를 검사한다."""

import os
import time

from tests.evidence import summarize

REPORT = """<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite name="pytest">
 <testcase classname="suite.test_a" name="test_ok"/>
 <testcase classname="suite.test_a.TestX" name="test_ok2"/>
 <testcase classname="suite.test_b" name="test_bad"><failure message="assert 1 == 2&#10;상세">trace</failure></testcase>
 <testcase classname="suite.test_c" name="test_skip"><skipped type="pytest.skip" message="Skipped: ruff 미설치"/></testcase>
 <testcase classname="suite.test_c" name="test_skip2"><skipped type="pytest.skip" message="Skipped: ruff 미설치"/></testcase>
 <testcase classname="suite.test_d" name="test_xf"><skipped type="pytest.xfail" message="알려진 결함"/></testcase>
</testsuite></testsuites>
"""


def test_통과_실패_스킵_xfail을_나누고_스킵은_사유별로_센다(tmp_path):
    report = tmp_path / 'junit.xml'
    report.write_text(REPORT, encoding='utf-8')
    text, failed = summarize(report)
    assert failed
    assert '| **합계** | 2 | 1 | 2 | 1 |' in text
    assert '`suite/test_b.py::test_bad` — assert 1 == 2' in text
    assert '스킵: ruff 미설치 (2건)' in text and 'xfail: 알려진 결함 (1건)' in text
    assert '`suite/test_a.py`' not in text  # 다 통과한 파일은 표에서 뺀다
    assert '⚠️' not in text


def test_오래된_리포트는_경고한다(tmp_path):
    report = tmp_path / 'junit.xml'
    report.write_text(REPORT.replace('<failure message="assert 1 == 2&#10;상세">trace</failure>', ''), encoding='utf-8')
    old = time.time() - 3 * 3600
    os.utime(report, (old, old))
    text, failed = summarize(report)
    assert not failed and '⚠️' in text


def test_0건_리포트와_깨진_리포트는_실패로_끝난다(tmp_path):
    from tests.evidence import main

    empty = tmp_path / 'empty.xml'
    empty.write_text('<testsuites><testsuite name="pytest"/></testsuites>', encoding='utf-8')
    text, failed = summarize(empty)
    assert failed and '0건' in text
    broken = tmp_path / 'broken.xml'
    broken.write_text('<testsuites><testsuite', encoding='utf-8')
    assert main(['x', str(broken)]) == 1
    assert main(['x']) == 2


def test_error_요소도_실패로_센다(tmp_path):
    report = tmp_path / 'junit.xml'
    report.write_text(
        '<testsuites><testsuite><testcase classname="suite.test_e" name="t">'
        '<error message="fixture 실패">x</error></testcase></testsuite></testsuites>',
        encoding='utf-8',
    )
    text, failed = summarize(report)
    assert failed and 'fixture 실패' in text


# ── 수용 기준(AC) ────────────────────────────────────────────────────────────────────────────

AC_REPORT = """<testsuites><testsuite>
 <testcase classname="pkg.test_fake" name="test_ok"/>
 <testcase classname="pkg.test_fake" name="test_param[a]"/>
 <testcase classname="pkg.test_fake" name="test_param[b]"><failure message="b 실패">x</failure></testcase>
 <testcase classname="pkg.test_fake.TestC" name="test_m"/>
 <testcase classname="pkg.test_fake" name="test_skip"><skipped type="pytest.skip" message="환경 없음"/></testcase>
</testsuite></testsuites>
"""
FAKE_TESTS = """
def test_ok(): ...
def test_param(x): ...
def test_skip(): ...
def test_never(): ...
class TestC:
    def test_m(self): ...
def helper(): ...
"""


def _ac_setup(tmp_path):
    from tests.evidence import ac_index

    (tmp_path / 'pkg').mkdir()
    (tmp_path / 'pkg' / 'test_fake.py').write_text(FAKE_TESTS, encoding='utf-8')
    report = tmp_path / 'junit.xml'
    report.write_text(AC_REPORT, encoding='utf-8')
    return ac_index(report)


def test_AC_줄마다_이어진_테스트의_결과를_판정한다(tmp_path):
    from tests.evidence_ac import FAILED, MANUAL, MISSING, NOT_RUN, PASSED, judge

    index = _ac_setup(tmp_path)
    cases = {
        '- [ ] AC-1 통과 → `pkg/test_fake.py::test_ok` · `pkg/test_fake.py::TestC::test_m`': PASSED,
        '- [ ] AC-2 매개변수 하나라도 실패 → `pkg/test_fake.py::test_param`': FAILED,
        '- [ ] AC-3 스킵은 증명 못 함 → `pkg/test_fake.py::test_skip`': NOT_RUN,
        '- [ ] AC-4 파일 통째 — 안 돈 테스트가 있다 → `pkg/test_fake.py`': FAILED,
        '- [ ] AC-5 없는 이름 → `pkg/test_fake.py::test_gone`': MISSING,
        '- [ ] AC-6 없는 파일 → `pkg/test_nope.py`': MISSING,
        '- [x] AC-7 사람이 본다 → 수동': MANUAL,
        '- [ ] AC-8 이어진 테스트 없음': MISSING,
        '- [ ] 번호 없는 줄': MISSING,
    }
    assert {line: judge(line, index, tmp_path)[2] for line in cases} == cases


def test_파일_통째_토큰은_정의된_테스트가_다_돌아야_통과다(tmp_path):
    from tests.evidence_ac import NOT_RUN, judge_token

    index = _ac_setup(tmp_path)
    index.pop('pkg/test_fake.py::test_param')  # 실패 케이스를 빼도 test_never·test_skip이 안 돌았다
    assert judge_token('pkg/test_fake.py', index, tmp_path) == NOT_RUN


def test_수용_기준_절만_읽는다():
    from tests.evidence_ac import acceptance_lines

    body = '## 배경\n- [ ] AC-0 배경의 체크박스\n## 수용 기준\n- [ ] AC-1 a → 수동\n본문\n- [x] AC-2 b → 수동\n## 관련\n- [ ] AC-9 x\n'
    assert acceptance_lines(body) == ['- [ ] AC-1 a → 수동', '- [x] AC-2 b → 수동']
    assert acceptance_lines('## 완료 기준\n- [ ] AC-1 a\n') == []


def test_수용_기준_종료_코드(tmp_path, monkeypatch, capsys):
    from tests import evidence_ac
    from tests.evidence import main

    report = tmp_path / 'junit.xml'
    report.write_text(
        '<testsuites><testsuite><testcase classname="tests.test_evidence" name="test_error_요소도_실패로_센다"/>'
        '</testsuite></testsuites>',
        encoding='utf-8',
    )
    good = tmp_path / 'good.md'
    good.write_text(
        '## 수용 기준\n- [ ] AC-1 a → `tests/test_evidence.py::test_error_요소도_실패로_센다`\n', encoding='utf-8'
    )
    assert main(['x', str(report), '--ac-file', str(good)]) == 0
    assert '| AC-1 |' in capsys.readouterr().out
    loose = tmp_path / 'loose.md'
    loose.write_text(
        '## 수용 기준\n- [ ] AC-1 a → `tests/test_evidence.py::test_통과_실패_스킵_xfail을_나누고_스킵은_사유별로_센다`\n',
        encoding='utf-8',
    )
    assert main(['x', str(report), '--ac-file', str(loose)]) == 3
    monkeypatch.setattr(evidence_ac, 'issue_body', lambda number, root: None)
    assert main(['x', str(report), '--issue', '1']) == 4
    assert main(['x', str(report), '--issue', '1', '--ac-file', str(good)]) == 2
