# 발표 자료 남은 할 일 (TODO)

> 팀 내부용. 마지막 정리: 2026-12-10. 최종 제출 2026-12-13.
> 대상: `15min_pothole_presentation.pptx` (38장), `presentation_script.md`.
> 덱에서는 **빨간 "TODO · TO BE REVISED" 상자**, 대본에서는 **`> TODO` 줄**로 같은 위치가 표시되어 있습니다.
> 끝낸 항목은 빨간 상자와 `> TODO` 줄을 지우고, 이 파일에서도 체크하세요.

## 꼭 해야 할 것

- (없음 — 모두 완료)

- [x] **34번 후보 비교 그림 교체 (완료 2026-12-11)**
  - 새 그림: `outputs/figures/fig_qual_models_grid.png` (행: base / 640+480 앙상블(avg) / 480+320 앙상블(avg) / @480 / @320), 같은 8장면.
  - 생성 스크립트: `report/build_qual_models_grid.py` (캐시된 val 예측 + `src/eval/ensemble.fuse` avg 규칙, 각 run의 val-fixed 임계값, 단일 seed s42). GPU 추론 불필요.
  - 덱 반영 완료: 34번 슬라이드 이미지 교체, 빨간 TODO 상자 삭제, 오른쪽 후보 목록·캡션·발표자 노트·대본 34번 문단을 새 후보로 수정.

## 확인하면 좋은 것

- [ ] **대본 시간 재기:** 1,966단어 ≈ 13.6분(145단어/분), 천천히 읽으면(130단어/분) ≈ 15.1분. 녹화 전 소리 내어 한 번 재 보기.
- [ ] **슬라이드 순서를 바꾸면 "slide N" 참조도 고치기:** 8번(→13, 18), 33번 하단(→23), 35번(→33), 36번(→35)에 다른 슬라이드 번호가 적혀 있음. 대본에도 "slide 10", "slide 18" 등이 있음.
- [ ] **10번 앙상블 구조도(팀원 이미지)를 다시 만들면:** 하단 설명과 오른쪽 아래 비용 상자는 이미지 위에 덮은 도형(`Caption fix …`, `Cost box fix …`)이므로 같이 지우거나 맞추기.
- [ ] **덱을 고친 뒤에는 PDF 다시 내보내기** (`15min_pothole_presentation.pdf`).
- [ ] **대본을 고치면 발표자 노트도 같이 고치기:** 15분 덱의 발표자 노트에는 `presentation_script.md`의 슬라이드별 내레이션이 그대로 들어가 있음(34번 노트 맨 앞에는 TODO 문구).

## 참고 파일

- `script_overview_ko.md`: 15분 발표 흐름과 핵심 수치, 예상 질문 정리.
- `script_cut_plan_ko.md`: 대본 줄이기 기록과 과제 문서 Step 1–5 대응표.
- 그림 다시 만들기: `report/build_*.py` (예: 7번 구조도는 `report/build_arch_figure.py`).
- 덱 용량: 영상이 들어가 약 40 MB.
