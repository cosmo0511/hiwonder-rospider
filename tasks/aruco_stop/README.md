# aruco_stop: 마커 보고 걸어가 멈추기 + 위치 보정 (로봇 Jetson 코드 사본)

로봇 Jetson 의 `~/aruco_stop/`, `~/run_full.sh` 를 가져온 것. 로봇 쪽이 원본이다.

| 파일 | 내용 |
|---|---|
| `run_full.sh`, `cam_home.py`, `cam_track.py` | 2026-12-12 로봇에서 가져온 원본 (21번만 고개 따라가기) |
| `temp_watch.py` | 보행 중에도 같이 켜 두는 서보 온도·전압 감시 (ROS 서비스로 읽음). **실물 미검증** |
| `run_full2.sh`, `cam_home2.py`, `cam_track2.py` | 21번 + 22번 두 관절로 고개 따라가기. **실물에서 아직 안 돌려 봄** |

## 21번 + 22번 버전

- 21번(joint3), 22번(joint4)은 둘 다 앞뒤 숙임(-y) 관절이고 카메라는 link4 에 붙어 있어서, 두 각도의 합이 카메라 각도다 (URDF 기준).
- 숙일 양을 계산해서 `--split` 비율만큼 22번, 나머지를 21번에 준다. 한쪽이 범위 끝(±range 또는 서보 0~1000)에 닿으면 남는 양을 다른 쪽이 맡는다.
- 19번(joint1, z축 회전)은 원본처럼 고정.
- 22번만 토크 고정하고 움직이지 않으려면 `--split 0 --range2_ticks 0`.
- 22번도 1칸 = 0.24도로 가정 (21번과 같은 서보일 때 맞음. 미확인).

로봇에 올리기:
```
scp cam_home2.py cam_track2.py ubuntu@<로봇IP>:~/aruco_stop/
scp run_full2.sh ubuntu@<로봇IP>:~/
```

처음 할 것 (세운 상태, 큰 태그가 화면에 보이게):
```
cd ~/aruco_stop && python3 cam_home2.py 92
python3 cam_track2.py --mode check --tilt_id 21 --tilt2_id 22
```
나온 `--tilt_sign`, `--tilt2_sign` 으로 `bash ~/run_full2.sh 0.47 <tilt_sign> 3p <tilt2_sign> 0.5`.
