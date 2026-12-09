# gpuq

공유 Linux GPU 서버에서 여러 사용자가 순서를 지켜 GPU를 쓰게 하는 협력형 큐.
데몬도 root도 필요 없다. 공유 폴더 하나와 Python 파일 하나로 동작한다.

- **normal 작업**: 제출 순서대로 실행되고 중간에 끊기지 않는다.
- **preemptible 작업**: GPU가 유휴일 때만 실행되고, normal 작업이나 gpuq를 쓰지 않는 사용자가 계산을 시작하면 체크포인트를 저장하고 비켜준다. 유휴 상태로 돌아오면 이어서 실행된다.
- **gpuq를 쓰지 않는 프로세스**: 관찰만 하고 절대 건드리지 않는다.

[gpushare](https://github.com/idsia-robotics/gpushare)의 "데몬 없는 공유 폴더" 구조에서 출발했다.

> **상태: 초기 버전.** 가짜 GPU 백엔드로 시나리오 테스트는 통과했지만 실제 GPU 서버 검증은 진행 중이다.

## 설치

요구 사항: Linux, NVIDIA 드라이버, Python 3.8 이상. `pynvml`이 있으면 사용하고 없으면 `nvidia-smi`로 대체한다.

```bash
# 관리자, 서버당 한 번
sudo GPUQ_ROOT=/srv/gpuq python3 gpuq.py init
sudo ln -s "$PWD/gpuq.py" /usr/local/bin/gpuq

# 사용자
gpuq doctor
```

## 사용

```bash
gpuq status                                          # GPU, 작업, gpuq 밖 프로세스
gpuq run --mem 20G -- python train.py                # normal
gpuq run --mem 20G --preemptible -- python train.py  # 유휴 시간에만 실행
gpuq cancel <job-id 또는 이름>
gpuq prune
```

preemptible 작업은 신호를 받으면 저장하고 종료할 수 있어야 한다.

```python
import gpuq_ckpt
gpuq_ckpt.install()
for step in range(start_step, total_steps):
    train_one_step()
    if gpuq_ckpt.should_stop():
        save_checkpoint()
        gpuq_ckpt.exit_for_resume()
```

## 테스트

```bash
python3 tests/test_scenarios.py   # GPU 없이 실행 가능
```

규칙, 상태 기계, 설정값, 알려진 한계는 [DESIGN.md](DESIGN.md)에 있다.

## 라이선스

MIT
