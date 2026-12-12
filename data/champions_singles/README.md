# Pokémon Champions 싱글 데이터 (2026-11-25 다운로드)

| 파일 | 내용 | 출처 |
|---|---|---|
| `bss.parquet` | Champions Battle Stadium Singles 27,914경기 (Reg M-A 21,210 / M-B 6,704, 2026-04-11 ~ 2026-10-04). 열: id, format, players, log(원문 로그), uploadtime, views, formatid, rating | Hugging Face `HolidayOugi/pokemon-showdown-replays`, 파일 `[Gen 9] CHAMPIONS BATTLE STADIUM SINGLES.parquet` (2026-10-05 커밋, sha256 ae699b68dfe216d4…). 라이선스 명시 없음 |

- 팀 시트(`|showteam|`)가 없다. 상대 기술은 쓰기 전까지 알 수 없고, 팀 미리보기(`|poke|`)로 포켓몬 종류만 보인다.
- 상성 계산에는 `../champions/dex/`의 도감·타입 상성표를 쓴다 (도감에 없는 포켓몬이 드물게 있음, 점검 시 0.02% 행).
- 읽으려면 pandas + pyarrow가 필요하다.
