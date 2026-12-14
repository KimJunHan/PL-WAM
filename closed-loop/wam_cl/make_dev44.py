# B2D 220 경로에서 시나리오 종류(44)마다 1 개씩 뽑은 개발 세트(dev44). 6 경로 조정 세트(routes_ctrl6.xml)는 뺌, 시드 0 고정.
#   python3 rl/wam_cl/make_dev44.py  →  rl/wam_cl/routes_dev44.xml (+ routes_dev44_ids.json: 종류 → 경로 id)
import collections, json, os, random, xml.etree.ElementTree as ET
H = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(H, "../../third_party/PseudoLanguage-WAM/bench2drive/leaderboard/data/bench2drive220.xml")
ex = {r.get("id") for r in ET.parse(os.path.join(H, "routes_ctrl6.xml")).getroot().iter("route")}
root = ET.parse(SRC).getroot()
by = collections.defaultdict(list)
for r in root.findall("route"):
    ty = [s.get("type") for s in r.iter("scenario")]
    assert len(ty) == 1
    by[ty[0]].append(r)
rng = random.Random(0)
pick = {t: rng.choice([r for r in rs if r.get("id") not in ex]) for t, rs in sorted(by.items())}
keep = {id(r) for r in pick.values()}
for r in list(root):
    if id(r) not in keep:
        root.remove(r)
ET.ElementTree(root).write(os.path.join(H, "routes_dev44.xml"), encoding="utf-8", xml_declaration=True)
json.dump({t: r.get("id") for t, r in pick.items()}, open(os.path.join(H, "routes_dev44_ids.json"), "w"), indent=1)
print(len(root), collections.Counter(r.get("town") for r in root))
