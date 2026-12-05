# KMS 배포 — ICCS 앱 서버 + 워커 전용 서버

KMS를 도커 compose로 올린다. 구성은 ICCS 서비스 관례를 따른다
(사설 레지스트리 이미지 · `isac-cc-application-network` · NAS `/data/nas/cc-app` · `ccadmin:admin`).

- API(`kms-api`): ICCS 앱 서버 **2대 모두**. 포트를 서버 밖으로 열지 않는다 — 같은 서버의 customer-service가
  도커 네트워크 안에서 `http://kms-api:<KMS_API_PORT>`로 부른다(인증 없는 API라 노출하지 않는다). 실측 최대 약 250MB.
- 워커(`kms-worker`): **워커 전용 서버 1대**(`--worker-only`). 업로드 색인(docling 변환, 메모리 상한 3g)과 정리 작업을 돈다.
  앱 서버에는 두지 않는다 — 앱 서버 여유 메모리(대당 약 2GB)가 워커 정상상태(약 2.4GB)보다 작아,
  넘치면 호스트 OOM이 ICCS 서비스를 죽일 수 있다. 같은 서버에 OpenSearch를 함께 둔다.
- 업로드 원본: NAS `/data/nas/cc-app/kms/blob`. DB에 절대경로가 저장되므로 모든 컨테이너가 같은 경로로 본다.

## 사전 준비

공통(서버마다 1회):

1. NAS 폴더: `mkdir -p /data/nas/cc-app/kms/blob && chown -R 1001:1002 /data/nas/cc-app/kms` (NAS 공유라 한 서버에서만)
2. 앱 설정: `/app/isac-cc-application/backend/kms/kms.env` — `deploy/kms.env.example`을 복사해 채운다.
   빈 값(`KEY=`)은 필수, 주석(`# KEY=`)은 선택 키다 — 빈 값으로 남기면 빈 문자열이 들어가 기동이 실패한다.
   **저장소에 커밋하지 않는다.** 이미지에는 개발계 설정이 없어서, 빠뜨린 키는 개발계가 아니라 localhost로 가서 실패로 드러난다.
3. 서버에서 레지스트리 로그인(`docker login <레지스트리>`) — ICCS 이미지를 받는 계정과 같다.
4. DB·Redis(1회) — 아래 「DB·Redis 준비」.

ICCS 앱 서버: 도커 네트워크 `isac-cc-application-network`가 ICCS 배포 때 이미 있다(없으면 스크립트가 멈춘다).

워커 전용 서버(새로 받는 서버):

- NAS를 앱 서버와 **같은 경로** `/data/nas/cc-app`로 마운트한다(다르면 워커가 원본을 못 찾아 색인이 실패한다).
- 배포 계정이 도커를 쓸 수 있고, `/app/isac-cc-application/backend/kms`를 만들 수 있어야 한다.
- DB·Redis·OpenSearch에 닿아야 한다. 도커 네트워크는 없으면 스크립트가 만든다.

## DB·Redis 준비 (1회)

KMS는 ICCS의 관리형 PostgreSQL·Redis(NCP Cloud DB for PostgreSQL / Cloud DB for Cache)를 같이 쓴다.
경계는 **스키마·계정·Redis DB 번호**로 나눈다 — 인스턴스를 새로 만들거나 ICCS DB를 재시작하지 않는다.

### PostgreSQL — ICCS DB 안의 `kms` 스키마, KMS 전용 계정

1. 콘솔: Cloud DB for PostgreSQL → DB 관리 → DB User 관리에서 계정 `kms`를 만든다(비밀번호는 사람이 정한다).
2. DB 소유자 계정(관리자 권한 아님)으로 접속해 스키마와 `pg_trgm`을 준비한다. 스키마 소유권은 `kms`에게 넘기지 않고
   사용·생성 권한만 준다 — 관리자가 아닌 계정은 다른 계정에게 소유권을 넘길 수 없다(`must be able to SET ROLE`).

   ```sql
   CREATE SCHEMA IF NOT EXISTS kms;
   CREATE EXTENSION IF NOT EXISTS pg_trgm WITH SCHEMA kms;   -- 이미 있으면 그대로 둔다(설치된 스키마는 아래로 확인)
   GRANT USAGE, CREATE ON SCHEMA kms TO kms;
   SELECT has_schema_privilege('kms', 'cdb_admin', 'USAGE');  -- t여야 한다
   SELECT extnamespace::regnamespace FROM pg_extension WHERE extname = 'pg_trgm';  -- kms가 아니면 그 스키마를 search_path에 더한다
   ```

   - `pgvector`는 콘솔(Extension 관리)로 설치되며 `cdb_admin` 스키마에 있다. 새로 설치하면 **DB 서버가 재시작**되므로
     pgvector가 이미 설치된 ICCS DB를 쓴다. 답변 캐시 인덱스(HNSW)는 pgvector 0.5 이상이 필요하다.
   - 마지막 줄이 `f`면 `kms`가 `vector` 타입을 못 쓴다 — 소유자 계정이 `GRANT USAGE ON SCHEMA cdb_admin TO kms;`를
     시도하고, 권한이 없다고 나오면 콘솔 DB User 권한 관리나 NCP 문의로 연다.
   - `pg_trgm`이 이미 다른 스키마(예: `public`)에 있으면 `CREATE EXTENSION`은 그냥 넘어가므로, 그 스키마를
     3단계의 `search_path`와 4단계의 `DB_SEARCH_PATH`에 **둘 다** 더한다(예: `kms,cdb_admin,public`). 빠뜨리면 `gin_trgm_ops` 인덱스가 실패한다.
   - `kms` 계정에는 ICCS 테이블 권한을 주지 않는다(별도 GRANT 없음).
3. `kms` 계정으로 스키마를 적용한다. 앱 쿼리처럼 `search_path`로 테이블 위치가 정해진다. 한 문장이라도 실패하면 멈추고 전부 되돌린다.

   ```bash
   PGOPTIONS='-c search_path=kms,cdb_admin' psql -v ON_ERROR_STOP=1 --single-transaction -h <DB 호스트> -p <포트> -U kms -d <ICCS DB명> -f schema.sql
   ```

   `schema.sql`의 `CREATE EXTENSION IF NOT EXISTS`는 확장이 이미 있으면 그냥 넘어간다.
   **이후 스키마 변경(`schema.sql` 재적용·ALTER)도 `kms` 계정으로 한다** — 테이블 소유자가 `kms`라 DB 소유자 계정으로는
   `must be owner of table`로 실패한다.
4. `kms.env`: `DATABASE_URL`은 `kms` 계정, `DB_SEARCH_PATH=kms,cdb_admin`(2번에서 `pg_trgm` 스키마가 다르면 그것도).
   커넥션 풀은 기본값(프로세스당 50 + overflow 50)을 쓴다 — API 2대 + 워커 최대 300. ICCS DB `max_connections`(콘솔에서 확인)
   안에 드는지 배포 전에 본다. 답변 생성이 끝날 때까지 턴이 커넥션을 쥐고 있어 **동시 처리량이 풀 크기에 묶인다**
   (풀이 모자라면 30초 대기 후 500 — 로컬 실측에서 풀 5+5일 때 동시 25턴 중 10턴만 성공).

### Redis — 같은 관리형 Redis의 1번 DB

- `REDIS_URL=redis://:<비밀번호>@<Redis 호스트>:<포트>/1` — ICCS는 0번을 쓴다. 키 공간만 나뉘고 메모리·서버는 공유한다
  (콘솔의 Flush All은 모든 번호를 지운다).
- 관리형 Redis는 주소 하나로 붙는다(운영은 이중화를 NCP가 같은 주소 뒤에서 처리) — Sentinel 설정은 필요 없다.
- 첫 배포 때 1번 DB 접속을 확인한다(`redis-cli -n 1 PING`).

### 네트워크(ACG)

- ICCS 앱 서버는 이미 DB·Redis ACG에 허용돼 있다.
- **워커 전용 서버**는 새로 받는 서버라 DB·Redis ACG에 그 서버의 사설 IP(또는 서버 ACG)를 허용해야 한다.

## 빌드

```bash
KMS_DOCKER_REGISTRY=<레지스트리 host:port> deploy/build-docker.sh prod 1.0.0
```

이미지 이름: `<레지스트리>/isac-cc/cc-app-be-kms-service:<버전>-<환경>`. 아키텍처는 linux/amd64로 고정한다.
docling 모델(레이아웃·표)이 이미지 안 `/opt/docling-models`에 들어가므로 서버는 모델을 받으러 나가지 않는다.

## 배포

```bash
export KMS_DOCKER_REGISTRY=<레지스트리 host:port> KMS_SSH_USER=<계정> KMS_SSH_PORT=<SSH 포트>
deploy/deploy-docker.sh prod <앱 서버1> 1.0.0                 # API
deploy/deploy-docker.sh prod <앱 서버2> 1.0.0                 # API
deploy/deploy-docker.sh prod <워커 서버> 1.0.0 --worker-only   # 워커
```

- 포트를 바꾸려면 `KMS_API_PORT=<포트>`를 함께 준다(기본 19090). customer-service의 `kms.base-url`도 같은 포트로 맞춘다.
- 스크립트는 사전 준비(kms.env·NAS 폴더·네트워크)를 확인하고, 서버에 compose와 `.env`(이미지·포트)를 둔 뒤 띄운다.
  API는 healthy가 될 때까지 최대 120초, 워커는 20초 동안 재시작 없이 살아 있는지 확인한다.
- 모드마다 반대쪽 컨테이너는 내린다(앱 서버의 워커, 워커 서버의 API) — 배치를 바꿀 때 옛 자리에 남지 않게.
  워커가 잠깐 두 대가 되어도 정리 작업은 Redis 기준으로 하나만 돈다(메모리만 두 배).

## 운영

서버의 `/app/isac-cc-application/backend/kms`에서:

```bash
docker compose ps
docker logs -f kms-api          # 로그는 표준 출력 — 로테이션 100m × 3
docker compose up -d kms-api    # 재기동(.env의 이미지·포트를 그대로 쓴다)
docker inspect -f '{{.State.OOMKilled}}' kms-worker   # 워커가 메모리 상한으로 죽었는지
```

컨테이너는 `restart: unless-stopped` — 죽거나 서버가 재부팅되면 다시 뜬다(사람이 멈춘 것은 그대로).
