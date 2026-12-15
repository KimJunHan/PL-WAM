# 신규(2026-12-15): 저장소의 leaderboard_evaluator(무수정)를 그대로 부르되 날씨 표 경로만 공식 파일로 바꾼다
#   (원본은 저장소에 없는 bench2drive/leaderboard/data/weather.xml 을 읽는다 → 경로마다 실패). 인자는 원본과 같다.
import os
import xml.etree.ElementTree as ET

import leaderboard.leaderboard_evaluator as E

WEATHER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "b2d_official_routes_55831bf", "weather.xml")


def get_weather_id(cond, _cases=ET.parse(WEATHER).getroot().findall("case")):
    """원본 get_weather_id 와 같은 규칙."""
    for case in _cases:
        if all(str(getattr(cond, k)) == v for k, v in case[0].items() if k != "route_percentage"):
            return case.items()[0][1]
    return None


E.get_weather_id = get_weather_id
if __name__ == "__main__":
    E.main()
