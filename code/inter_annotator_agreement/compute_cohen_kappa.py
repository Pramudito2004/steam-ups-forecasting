# -*- coding: utf-8 -*-
"""
Hitung Cohen's kappa antar-anotator untuk label topik (15 game, 481 topik).
Alur:
  1. Baca label teks-bebas anotator 1 & anotator 2 (kolom H = 'LABEL TOPIK').
  2. Golongkan tiap label -> 1 dari 12 kategori (codebook), IDENTIK utk keduanya.
  3. Sejajarkan per (game, Topic ID) -> hitung Cohen's kappa.
Label yang tak tertangkap keyword -> ditandai 'REVIEW' untuk diputus manual.

Pakai:
  python hitung_kappa.py <file_anotator1.xlsx> <file_anotator2.xlsx>
Default anotator1 = Topic_Labeling_Anotasi_15Game_KIRIM_fix.xlsx
"""
import sys, re, openpyxl

A1 = sys.argv[1] if len(sys.argv) > 1 else 'Topic_Labeling_Anotasi_15Game_KIRIM_fix.xlsx'
A2 = sys.argv[2] if len(sys.argv) > 2 else None  # diisi setelah anotator 2 selesai

# --- codebook: (kategori, [keyword]) dicek BERURUTAN, aturan pertama yang cocok menang ---
# Urutan sengaja: spesifik (fair-play, platform, teknis, developer) sebelum umum,
# supaya mis. "Rockstar Account" -> Platform (bukan Developer) & "Rockstar Launch" -> Technical.
RULES = [
    ('5 Cheating & Fair Play', ['cheat','hack','aimbot','anti-cheat','anticheat','cheater','hacker','smurf',' bot']),
    ('12 Account & Platform',  ['account','login','steam link','email',' ban','ps4','ps5','xbox','mac ','mac comp','linux','steam deck','console','platform']),
    ('4 Technical Issues',     ['bug','crash','launch','freeze','fps','optim','performance','server','ping','lag','desync','autosave','save file','save system','save corruption','glitch','broken','pc port',' port',' update','patch','disconnect','connection','npc traffic','npc issue','stability','loading']),
    ('13 Developer & Publisher',['developer','publisher',' studio','larian','projekt','cdpr','rockstar','krafton','creative assembly','concernedape','scs','valve','newell','respawn','fromsoftware','from software','miyazaki','legendoftotalwar','streamer quitting']),
    ('7 Monetization DLC Mods',['dlc','price',' value','microtransaction','money','opressor','paid','expensive','worth','free-to-play','free to play','f2p','purchase','buy','sale','eula','terms of service','subscription',' mods',' mod ','modding','fivem','lspdfr','truckersmp','skin','heirloom','loot','battle pass','cosmetic','monetization','downloadable content','expansion','economy','griefing']),
    ('8 Comparisons',          ['comparison','compare','similarity','versus',' vs ','better than','skyrim','fortnite','fortinite','minecraft','harvest moon','league','titanfall','dark souls','within series','trilogy','other games','mobile version']),
    ('10 Humor & Memes',       ['meme','copypasta','humor','humour','joke','funny','sarcas','vulgar','abstract language','song lyric','crime memes','insanity','chest hair','chicken dinner','shoe store','recipe','strip','podcast','tautolog','one-liner','slang','selling the soul','selling your soul','family simulator','family insult','life-ruining','life ruining','dark health','non-english','broken english','multilingual','wordplay','settra','skaven','rat jokes','blood god','chaos chant','gandhi','simulator jokes','time sink jokes','review bombing','review template','review meta','hype & review','dementia','disease']),
    ('6 Multiplayer & Community',['multiplayer','co-op','coop','co op','community','toxic','matchmaking','friend','pvp','squad',' solo','online',' team','russian','chinese','behavior score','abandon','player base','playerbase',' rank','competitive','sweat','fandom',' fans','fanbase','new player','newcomer','first-time','first time','regional server','players']),
    ('3 Graphics & Audio',     ['graphic','visual','pixel art','art style','soundtrack','music','audio','sound']),
    ('2 Story Characters World',['story','character','world','lore','narrative','quest','atmospher','setting','immersi','dialog','cutscene','ending','arthur','night city','cowboy','western','writing','storytell','story-rich','romance','sexual','lgbtq','main character','chapter','act structure','act progression',' pacing','attention to detail','d&d','dnd','dungeon & dragon','honor mode','honour mode']),
    ('1 Gameplay & Mechanics', ['gameplay','mechanic','combat','movement','control','aim','recoil','gunplay','shooter','difficulty','challenge',' hard','turn-based','turn base','boss','fight','shoot','kill','build','strateg','farming','driving','souls-like','souls like','sandbox','grind','gwent','roach','4x','skill-based','loop','battle royale','truck','city','district','barbarian','moon lord','hero','balance','angler','guide npc','wiki','vehicle','horse','steering',' car ','map selection',' map','learning curve','early game','endgame','survival','faction','one more turn','realism','physics','crpg','civilization','moba','summoner','master mode','difficulty mode','content variety','world builder','immortal empires']),
    ('11 Playtime & Engagement',['addict','longevity','replay','playtime','play time',' hour','long-term','long term','time sink','enjoyment','waste of time','childhood','nostalg','aging','old game','obsession','cozy','relaxing','chill','peaceful','escapism','daily loop','stress relief','years after launch','timeless','lukewarm','long-term players']),
    ('9 General Sentiment',    ['good game','best game','great game','good ','best ','great ','peak','recommend','masterpiece','masterwork','love','perfect','amazing','nice game','positive','negative',' bad','garbage','worst','overall','favorite','favourite','greatest','praise','classic','review','fun','game of the year','goty','top game','memorable','appreciation','stress','anger','hatred','hate','frustrat','mental','stupid','ruin','uninstall','brain','impression','rating','mixed','unclear','quality','insult']),
]

def to_category(label):
    if not label: return None
    s = ' ' + str(label).strip().lower() + ' '
    for cat, kws in RULES:
        for kw in kws:
            if kw in s:
                return cat
    return 'REVIEW'

def read_labels(path):
    """-> dict {(sheet, topic_id): label_text}"""
    wb = openpyxl.load_workbook(path, read_only=True)
    out = {}
    for sh in wb.sheetnames:
        if sh == 'PANDUAN': continue
        ws = wb[sh]
        for r in ws.iter_rows(min_row=2, values_only=True):
            if r[1] is None:  # Topic ID kosong
                continue
            tid = r[1]
            lab = r[7] if len(r) > 7 else None
            out[(sh.strip(), tid)] = (str(lab).strip() if lab is not None else '')
    wb.close()
    return out

def cohen_kappa(y1, y2):
    cats = sorted(set(y1) | set(y2))
    idx = {c: i for i, c in enumerate(cats)}
    n = len(y1); k = len(cats)
    obs = sum(1 for a, b in zip(y1, y2) if a == b) / n
    # marginal
    m1 = [0]*k; m2 = [0]*k
    for a, b in zip(y1, y2):
        m1[idx[a]] += 1; m2[idx[b]] += 1
    exp = sum((m1[i]/n)*(m2[i]/n) for i in range(k))
    kappa = (obs - exp) / (1 - exp) if (1-exp) else 0.0
    return kappa, obs, exp

# ---------- DRY RUN (anotator 1 saja) ----------
lab1 = read_labels(A1)
cat1 = {k: to_category(v) for k, v in lab1.items()}
n_review = sum(1 for c in cat1.values() if c == 'REVIEW')
print('=== DRY RUN: mapping label ANOTATOR 1 ===')
print('total topik      :', len(lab1))
print('ter-mapping otomatis:', len(lab1) - n_review)
print('perlu REVIEW manual :', n_review)
from collections import Counter
dist = Counter(cat1.values())
print('\nSebaran kategori (anotator 1):')
for c, n in sorted(dist.items()):
    print('  %-28s %3d' % (c, n))
if n_review:
    print('\nLabel yang perlu REVIEW manual:')
    for (sh, tid), v in lab1.items():
        if cat1[(sh, tid)] == 'REVIEW':
            print('  [%s #%s] %r' % (sh, tid, v))

# ---------- KAPPA (kalau anotator 2 sudah ada) ----------
if A2:
    lab2 = read_labels(A2)
    cat2 = {k: to_category(v) for k, v in lab2.items()}
    keys = sorted(set(lab1) & set(lab2))
    # buang pasangan yang salah satunya REVIEW/ kosong -> laporkan
    usable = [k for k in keys if cat1[k] not in (None,'REVIEW') and cat2[k] not in (None,'REVIEW')]
    dropped = len(keys) - len(usable)
    y1 = [cat1[k] for k in usable]
    y2 = [cat2[k] for k in usable]
    print('\n=== COHEN\'S KAPPA ===')
    print('pasangan topik cocok :', len(keys))
    print('dipakai (non-REVIEW) :', len(usable), '(dibuang %d krn REVIEW/kosong)' % dropped)
    try:
        from sklearn.metrics import cohen_kappa_score
        kappa = cohen_kappa_score(y1, y2)
    except Exception:
        kappa, _, _ = cohen_kappa(y1, y2)
    agree = sum(1 for a, b in zip(y1, y2) if a == b) / len(y1)
    print('percent agreement    : %.1f%%' % (agree*100))
    print("Cohen's kappa        : %.3f" % kappa)
    # per-game
    print('\nPer-game agreement:')
    games = sorted(set(sh for sh, _ in usable))
    for g in games:
        sub = [(cat1[k], cat2[k]) for k in usable if k[0] == g]
        if sub:
            ag = sum(1 for a, b in sub if a == b)/len(sub)
            print('  %-26s n=%2d agree=%.0f%%' % (g, len(sub), ag*100))
else:
    print('\n(Anotator 2 belum ada -> kappa belum dihitung. Jalankan lagi dengan 2 argumen setelah anotator 2 selesai.)')
