"""관리형 PostgreSQL(ICCS DB) 배포 절차 — deploy/README.md의 SQL 그대로, 관리자가 아닌 계정으로 schema.sql이 적용되는지.

관리형 DB는 확장을 관리자만 설치하고(pgvector는 cdb_admin 스키마), 사람이 쓰는 계정은 DB 소유자일 뿐 관리자가 아니다.
그 구조를 테스트 DB에 임시 DB·계정으로 재현해 README의 준비 SQL → KMS 계정의 schema.sql 적용(두 번) → 권한 경계를 본다.

가정: 관리형 DB가 cdb_admin 스키마 사용을 일반 계정에 열어 둔다(GRANT USAGE … TO PUBLIC). 실제 동작은 배포 때
README의 확인 쿼리(has_schema_privilege)로 본다 — 이 테스트가 보장하는 것은 그 전제 위에서의 절차다.
"""

import os
import re
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import asyncpg
import pytest
import pytest_asyncio

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ManagedDb:
    database: str
    owner: str
    kms: str


def _server() -> tuple[str, int]:
    url = urlsplit(os.environ['DATABASE_URL'].replace('+asyncpg', ''))
    return url.hostname or '127.0.0.1', url.port or 5432


async def _connect(user: str, database: str) -> asyncpg.Connection:
    host, port = _server()
    return await asyncpg.connect(host=host, port=port, user=user, database=database)


def _readme_prepare_sql(kms_role: str) -> str:
    """README 「PostgreSQL」 절의 준비 SQL. 계정 이름만 테스트용으로 바꾼다(계정은 클러스터 전역이라 실행끼리 겹치지 않게)."""
    readme = (ROOT / 'deploy' / 'README.md').read_text(encoding='utf-8')
    assert '### PostgreSQL' in readme, 'README에 PostgreSQL 준비 절이 없다'
    match = re.search(r'```sql\n(.*?)```', readme[readme.index('### PostgreSQL') :], re.S)
    assert match, 'README PostgreSQL 절에 sql 블록이 없다'
    sql = match.group(1).replace('TO kms;', f'TO {kms_role};').replace("('kms',", f"('{kms_role}',")
    assert not re.search(r"\bTO kms\b|'kms',", sql), '바꾸지 못한 계정 이름이 남았다 — README 표기가 바뀌었다'
    return sql


async def _drop_all(admin: asyncpg.Connection, db: ManagedDb) -> None:
    for statement in (
        f'DROP DATABASE IF EXISTS {db.database} WITH (FORCE)',
        f'DROP ROLE IF EXISTS {db.kms}',
        f'DROP ROLE IF EXISTS {db.owner}',
    ):
        try:
            await admin.execute(statement)
        except asyncpg.PostgresError:
            pass  # 정리는 최선 — 하나가 실패해도 나머지를 지운다


async def _seed(db: ManagedDb, trgm_in_public: bool) -> None:
    """관리형 DB가 해 두는 상태: 관리자가 cdb_admin에 pgvector를 깔고 일반 계정에 그 스키마 사용을 연다."""
    setup = await _connect('postgres', db.database)
    try:
        await setup.execute('CREATE SCHEMA cdb_admin')
        await setup.execute('CREATE EXTENSION vector WITH SCHEMA cdb_admin')
        await setup.execute('GRANT USAGE ON SCHEMA cdb_admin TO PUBLIC')
        if trgm_in_public:
            await setup.execute('CREATE EXTENSION pg_trgm WITH SCHEMA public')
        await setup.execute('CREATE TABLE public.iccs_customer (id int)')
        await setup.execute(f'ALTER TABLE public.iccs_customer OWNER TO {db.owner}')
    finally:
        await setup.close()


@pytest_asyncio.fixture
async def make_db() -> AsyncIterator:
    created: list[ManagedDb] = []
    admin = await _connect('postgres', 'postgres')

    async def make(trgm_in_public: bool) -> ManagedDb:
        tag = uuid.uuid4().hex[:8]
        db = ManagedDb(database=f'iccs_{tag}', owner=f'owner_{tag}', kms=f'kms_{tag}')
        created.append(db)
        await admin.execute(f'CREATE ROLE {db.owner} LOGIN')
        await admin.execute(f'CREATE ROLE {db.kms} LOGIN')
        await admin.execute(f'CREATE DATABASE {db.database} OWNER {db.owner}')
        await _seed(db, trgm_in_public)
        return db

    try:
        yield make
    finally:
        try:
            for db in created:
                await _drop_all(admin, db)
        finally:
            await admin.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('trgm_in_public', 'search_path'),
    [(False, 'kms, cdb_admin'), (True, 'kms, cdb_admin, public')],
    ids=['pg_trgm_새로_설치', 'pg_trgm_이미_public에'],
)
async def test_INV92_README_절차로_관리자가_아닌_KMS_계정이_schema_sql을_kms_스키마에_적용한다(
    make_db, trgm_in_public: bool, search_path: str
) -> None:
    db = await make_db(trgm_in_public)
    owner = await _connect(db.owner, db.database)
    try:
        await owner.execute(_readme_prepare_sql(db.kms))
        assert await owner.fetchval("SELECT has_schema_privilege($1, 'cdb_admin', 'USAGE')", db.kms)
    finally:
        await owner.close()

    schema_sql = (ROOT / 'schema.sql').read_text(encoding='utf-8')
    kms = await _connect(db.kms, db.database)
    try:
        await kms.execute(f'SET search_path = {search_path}')
        await kms.execute(schema_sql)
        await kms.execute(schema_sql)  # 재적용도 안전해야 한다(재배포·누락 보정)

        tables = await kms.fetchval("SELECT count(*) FROM pg_tables WHERE schemaname = 'kms'")
        stray = await kms.fetchval(
            'SELECT count(*) FROM pg_tables WHERE tableowner = $1 AND schemaname <> $2', db.kms, 'kms'
        )
        hnsw = await kms.fetchval("SELECT count(*) FROM pg_indexes WHERE schemaname = 'kms' AND indexdef ~ 'hnsw'")
        trgm = await kms.fetchval(
            "SELECT count(*) FROM pg_indexes WHERE schemaname = 'kms' AND indexdef ~ 'gin_trgm_ops'"
        )
        assert tables > 0 and stray == 0, 'KMS 테이블은 kms 스키마에만 생겨야 한다'
        assert hnsw == 1, '답변 캐시 HNSW 인덱스(cdb_admin의 vector 연산자)'
        assert trgm >= 1, 'pg_trgm 인덱스'

        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await kms.fetch('SELECT * FROM public.iccs_customer')
    finally:
        await kms.close()


@pytest.mark.asyncio
async def test_pg_trgm이_public에_있는데_search_path에_빠뜨리면_적용이_실패한다(make_db) -> None:
    """README가 '둘 다 더한다'고 적은 이유 — 빠뜨리면 gin_trgm_ops를 못 찾는다."""
    db = await make_db(trgm_in_public=True)
    owner = await _connect(db.owner, db.database)
    try:
        await owner.execute(_readme_prepare_sql(db.kms))
    finally:
        await owner.close()
    kms = await _connect(db.kms, db.database)
    try:
        await kms.execute('SET search_path = kms, cdb_admin')
        with pytest.raises(asyncpg.UndefinedObjectError):
            await kms.execute((ROOT / 'schema.sql').read_text(encoding='utf-8'))
    finally:
        await kms.close()
