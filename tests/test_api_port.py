"""API 기본 포트는 실행·배포 설정과 문서 전부에서 19090 하나다 — 한 곳만 남아도 띄운 서버와 안내가 어긋난다."""

import re
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
API_PORT = '19090'
FILES = [
    'Dockerfile',
    'docker-compose.yml',
    'deploy/docker-compose.yml',
    'deploy/deploy-docker.sh',
    'deploy/README.md',
    'AGENTS.md',
    'README.md',
    'monitoring/prometheus.yml',
]


@pytest.mark.parametrize('path', FILES)
def test_API_포트는_19090이고_옛_8000이_남지_않는다(path: str) -> None:
    text = (_ROOT / path).read_text(encoding='utf-8')
    assert API_PORT in text, f'{path}에 API 포트 {API_PORT}가 없다'
    assert not re.search(r'(?<!\d)8000(?!\d)', text), f'{path}에 옛 포트 8000이 남았다 — {API_PORT}로 바꿔라'
