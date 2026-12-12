# 도감·기술·타입 상성표 (2026-11-12 다운로드)

| 파일 | 내용 | 출처 |
|---|---|---|
| `dex/showdown_pokedex.json` | 종족값, 타입, 폼 (Showdown ID 기준, 메가 포함) | https://play.pokemonshowdown.com/data/ |
| `dex/showdown_moves.json` | 기술 분류(물리/특수/변화), 위력, 타입, 대상, 효과 | 위와 같음 |
| `dex/pokeapi_types/` | 18개 타입 상성표 | https://pokeapi.co/api/v2/type/ |

- 원본에서 분석에 쓰는 필드만 남겼다. 지운 정보가 필요하면 위 출처에서 다시 받는다.
- 포켓몬 이름을 소문자로 바꾸고 영숫자만 남기면(`Floette-Eternal` → `floetteeternal`) Showdown ID가 된다.
