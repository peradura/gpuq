# gpuq 설계 노트

공유 GPU 서버에서 여러 사용자가 순서를 지켜 GPU를 쓰게 하는 협력형 큐다.
[gpushare](https://github.com/idsia-robotics/gpushare)의 "데몬 없이 공유 폴더만 쓴다"는 구조를 따른다.
여기에 **preemptible 등급**과 **gpuq를 쓰지 않는 사용자와의 공존**을 더했다.

## 1. 원칙

| 원칙 | 내용 |
|---|---|
| 자기 감시형 | 중앙 데몬이 없다. `gpuq run` 래퍼가 각자 GPU를 감시하고 자기 자식 프로세스에만 신호를 보낸다. root가 필요 없다. |
| 전부 관찰, 등록된 것만 제어 | GPU의 모든 프로세스를 읽는다. 공유 폴더에 등록되지 않은 PID는 "외부"로 보고 절대 건드리지 않는다. |
| 한 방향 양보 | preemptible만 양보한다. normal과 외부 프로세스는 양보하지 않는다. 그래서 서로 양보하다 멈추는 livelock이 없다. |
| 등록된 작업끼리는 큐로 결정 | 감지는 외부 프로세스에만 쓴다. gpuq 작업끼리의 순서는 제출 시각과 등급으로 정한다. |

## 2. 공유 폴더

```
/srv/gpuq/                 (GPUQ_ROOT, 서버마다 하나, 로컬 디스크)
  config.json              임계값 설정
  jobs/<job-id>.json       작업마다 파일 하나, 래퍼가 poll마다 갱신 (sticky 1777)
  jobs/<job-id>.cancel     취소 요청 표시 (작업 주인이 만든 것만 인정)
  locks/<gpu-uuid>.lock    GPU별 flock 파일 (0666)
```

- 작업 파일은 임시 파일에 쓴 뒤 `rename`으로 교체한다. 읽는 쪽이 반쯤 쓰인 파일을 보지 않는다.
- 판단과 상태 변경은 GPU별 `flock` 안에서 한다. 두 래퍼가 동시에 "내 차례"라고 판단하는 경쟁을 막는다.
- `heartbeat`가 `stale_sec`보다 오래된 작업은 죽은 것으로 보고 무시한다. 다른 사용자의 `/proc`을 볼 수 없는 서버(hidepid)에서도 동작한다.
- 작업 파일의 주인은 파일 안의 `user` 필드가 아니라 파일 소유자(uid)로 판단한다.

## 3. 프로세스 식별

1. 래퍼는 자식을 새 세션(`setsid`)으로 띄운다.
2. poll마다 NVML의 GPU 프로세스 목록에서 자기 자식 트리에 속한 PID를 골라낸다. 자기 프로세스의 `/proc`은 항상 읽을 수 있다.
3. 그 PID 목록을 자기 작업 파일의 `gpu_pids`에 적는다.
4. 다른 래퍼는 살아 있는 작업 파일들의 `gpu_pids` 합집합에 없는 PID를 **외부 프로세스**로 판정한다.

## 4. 상태 기계

```
waiting ──start──▶ running ──(exit 0)──▶ done
                     │  ▲                 failed (그 외 exit code)
        yield 신호   │  │ start
                     ▼  │
                  yielding ──(종료)──▶ suspended
```

- 자식이 exit code **75**로 끝나면 "체크포인트 저장함, 다시 실행해 달라"는 뜻이다. `suspended`로 가고 같은 명령을 다시 실행한다.
- exit code 0은 항상 완료다.
- yield 신호는 **메인 프로세스에만** 보낸다. 프로세스 그룹 전체에 보내면 핸들러가 없는 DataLoader worker가 죽는다.
- `grace_sec` 안에 끝나지 않으면 그룹에 SIGTERM, 그 뒤 `term_sec`이 지나면 SIGKILL을 보낸다. 자기 작업이므로 권한 문제가 없다.

## 5. 규칙

**normal이 시작할 조건** (모두 만족)
1. 같은 GPU의 대기 중 normal 가운데 제출이 가장 빠르다. (FIFO, 끼어들기 없음)
2. 실행 중인 preemptible이 없다. 있으면 최대 `normal_wait_preempt_sec`까지 기다린다.
3. `외부 프로세스 메모리 + 실행 중 normal의 예약 메모리 + 내 --mem ≤ GPU 전체 메모리`

**preemptible이 시작하거나 재개할 조건** (모두 만족)
1. 같은 GPU에 대기 중이거나 실행 중인 normal이 없다.
2. 실행 중인 다른 preemptible이 없다. (GPU당 하나)
3. 대기 중인 preemptible 가운데 제출이 가장 빠르다.
4. 외부 프로세스가 계산하지 않은 시간이 처음 시작은 `idle_before_start_sec`, 재개는 `resume_after_sec` 이상이다.
5. 메모리가 들어간다.

**preemptible이 양보할 조건** (하나라도 만족)
1. 같은 GPU에 normal이 대기 중이다.
2. 외부 프로세스의 sm%가 `sm_threshold` 이상인 상태가 `yield_after_sec` 이상 이어졌다.

양보 조건(30초)과 재개 조건(300초)이 다르기 때문에 경계에서 켜졌다 꺼졌다를 반복하지 않는다.
메모리만 잡고 계산하지 않는 외부 프로세스(유휴 Jupyter 커널)는 양보 사유가 아니다.

## 6. 기본 설정값

| 키 | 기본값 | 의미 |
|---|---|---|
| `poll_sec` | 5 | 감시 주기 |
| `stale_sec` | 30 | heartbeat가 이보다 오래되면 죽은 작업 |
| `sm_threshold` | 10 | 이 sm% 이상이면 계산 중 |
| `yield_after_sec` | 30 | 외부 계산이 이만큼 이어지면 양보 |
| `idle_before_start_sec` | 120 | preemptible 첫 시작 전 필요한 유휴 시간 |
| `resume_after_sec` | 300 | 재개 전 필요한 유휴 시간 |
| `grace_sec` | 120 | 체크포인트 저장에 주는 시간 |
| `term_sec` | 30 | SIGTERM 뒤 SIGKILL까지 |
| `normal_wait_preempt_sec` | 180 | normal이 preemptible 퇴장을 기다리는 최대 시간 |

## 7. 사용법

```bash
# 관리자, 서버당 한 번
sudo GPUQ_ROOT=/srv/gpuq python3 gpuq.py init

gpuq doctor                                   # 설치 상태와 hidepid 여부 확인
gpuq status [--json]                          # GPU, 작업, 외부 프로세스
gpuq run --mem 20G -- python train.py         # normal
gpuq run --mem 20G --preemptible -- python train.py
gpuq cancel <job-id 또는 이름>
gpuq prune                                    # 내 종료된 작업 파일 정리
```

preemptible 작업의 학습 코드:

```python
import gpuq_ckpt
gpuq_ckpt.install()
for step in range(start_step, total_steps):
    train_one_step()
    if gpuq_ckpt.should_stop():
        save_checkpoint()
        gpuq_ckpt.exit_for_resume()   # exit code 75
```

## 8. 검증

`python3 tests/test_scenarios.py`가 가짜 GPU 백엔드(`GPUQ_FAKE_NVML`)로 아래를 확인한다.

| 시나리오 | 확인 내용 |
|---|---|
| 외부 프로세스에 양보 | 계산 시작 → 체크포인트 저장 후 suspended → 유휴 후 같은 step에서 재개 → 완료 |
| 유휴 외부 프로세스 무시 | sm 0%로 메모리만 잡은 프로세스 때문에 양보하지 않음 |
| normal 우선 | normal 제출 → preemptible 퇴장 → normal 실행 → preemptible 재개, 동시 실행 없음 |
| preemptible 둘 | 둘이 동시에 GPU를 점유한 순간이 없고 둘 다 끝까지 완료 (livelock 없음) |
| normal FIFO와 메모리 | 안 들어가는 작업은 대기, 뒤 작업이 앞 작업을 건너뛰지 않음 |
| 취소와 실패 | cancel은 130, 실패는 자식의 exit code 그대로 |

**실제 GPU에서는 아직 실행하지 않았다.** pynvml 백엔드와 nvidia-smi 백엔드는 실서버에서 확인이 필요하다.

## 9. 알려진 한계와 다음 단계

| 항목 | 현재 | 방향 |
|---|---|---|
| Docker | 컨테이너 프로세스는 래퍼의 자식이 아니라 외부로 분류됨 | 컨테이너 ID 또는 `--label`로 매핑하는 adapter |
| 이미 떠 있는 프로세스 | 등록 불가 | `gpuq adopt <pid>` |
| 래퍼가 SIGKILL로 죽음 | 자식은 남고 외부 프로세스로 보임 | 자식 쪽 `PR_SET_PDEATHSIG` |
| 프로세스별 sm%를 못 읽는 GPU | 장치 전체 utilization으로 대체, 판단이 보수적 | DCGM 지원 |
| 등급 남용 | 모두 normal로 내면 의미가 없음 | normal에만 fair-share나 쿼터 |
| 굶는 preemptible | normal이 계속 오면 무한 대기 | 대기 시간에 따른 aging |
| 사용자 간 요청 | 없음 | gpushare의 ping과 inbox, 에이전트용 MCP |
| 메모리 격리 | 신고제, `gpuq_ckpt.apply_torch_memory_limit()`는 소프트 제한 | MPS 메모리 제한, MIG (H200) |
| 여러 서버 통합 뷰 | 없음 | 서버별 `status --json`을 모으는 읽기 전용 대시보드 |
