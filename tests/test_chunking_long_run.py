"""공백 없이 이어진 긴 덩어리 — 청킹 시간이 글 길이에 선형이어야 한다.

tiktoken은 한 덩어리를 통째로 병합해 덩어리 길이의 제곱으로 느려진다.
조각 크기를 셀 때만 긴 덩어리를 잘라 세고, 그런 덩어리가 없는 글의 토큰 수는 그대로여야 한다.
"""

import time

import pytest
from llama_index.core.utils import get_tokenizer

from rag.chunking import chunk_file
from rag.chunking.split import LONG_RUN_CHARS, run_safe_tokenizer

TIME_LIMIT_SECONDS = 30
RUN_CHARS = 200_000

NORMAL_TEXTS = [
    '환불은 결제일로부터 7일 이내에 신청할 수 있습니다. 단, 사용한 상품은 제외합니다.',
    'Refunds are available within 7 days.\n\n| 구분 | 금액 |\n|---|---|\n| 배송비 | 3,000원 |',
    '가' * (LONG_RUN_CHARS - 1) + ' 끝',  # 상한 바로 아래 덩어리는 손대지 않는다
    '',
]


@pytest.mark.parametrize('text', NORMAL_TEXTS)
def test_긴_덩어리가_없는_글은_토큰이_기본_토크나이저와_같다(text):
    base = get_tokenizer()
    assert run_safe_tokenizer(base)(text) == base(text)


def test_긴_덩어리만_잘라_세고_앞뒤_글은_그대로_센다():
    base = get_tokenizer()
    head, tail = '앞 문장입니다. ', ' 뒤 문장입니다.'
    run = 'A' * (LONG_RUN_CHARS * 3 + 7)
    got = run_safe_tokenizer(base)(head + run + tail)
    pieces = [run[i : i + LONG_RUN_CHARS] for i in range(0, len(run), LONG_RUN_CHARS)]
    assert got == base(head) + sum((base(p) for p in pieces), []) + base(tail)


@pytest.mark.parametrize('unit', ['A', '가'])
def test_공백_없는_20만_자_txt도_시간_상한_안에_원문_소실_없이_청킹된다(tmp_path, unit):
    path = tmp_path / 'run.txt'
    path.write_text(unit * RUN_CHARS, encoding='utf-8')

    started = time.perf_counter()
    chunks = chunk_file(path)
    elapsed = time.perf_counter() - started

    assert elapsed < TIME_LIMIT_SECONDS
    assert len(chunks) > 1
    assert all(set(c.text) == {unit} for c in chunks)
    assert sum(len(c.text) for c in chunks) >= RUN_CHARS


@pytest.mark.parametrize('unit', ['A', '가'])
def test_긴_덩어리는_상한보다_긴_조각으로_기본_토크나이저에_넘기지_않는다(unit):
    seen: list[int] = []

    def base(text: str) -> list[int]:
        seen.append(len(text))
        return []

    run_safe_tokenizer(base)('머리 ' + unit * (LONG_RUN_CHARS * 50 + 3) + ' 꼬리')
    assert seen and max(seen) <= LONG_RUN_CHARS


def test_상한_바로_아래_덩어리가_반복돼도_덩어리_찾기는_선형이다():
    text = ('가' * (LONG_RUN_CHARS - 1) + ' ') * 1000
    started = time.perf_counter()
    run_safe_tokenizer(lambda t: [])(text)
    assert time.perf_counter() - started < 1
