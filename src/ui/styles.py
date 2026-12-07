"""Global CSS for the Streamlit app (midnight blue, warm gold, ivory reading surfaces)."""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@500;600;700&family=Inter:wght@400;500;600&family=Noto+Serif+Devanagari:wght@400;500&display=swap');

:root {
  --midnight: #141B33;
  --midnight-2: #1F2A4D;
  --gold: #C9962B;
  --gold-deep: #9A6A14;
  --ivory: #FAF6EE;
  --paper: #FFFDF8;
  --line: #E6DCC6;
  --ink: #1B2340;
  --muted: #5E6478;
}

html, body, .stApp, [data-testid="stMarkdownContainer"] { font-family: 'Inter', system-ui, sans-serif; }
.stApp { background: var(--ivory); }
h1, h2, h3, .serif { font-family: 'Cormorant Garamond', Georgia, serif !important; color: var(--ink); letter-spacing: .2px; }
[data-testid="stMainBlockContainer"] { max-width: 1040px; padding-top: 1.2rem; }
[data-testid="stHeader"] { background: rgba(250,246,238,.96); backdrop-filter: blur(6px); border-bottom: 1px solid var(--line); }

/* ---------- hero ---------- */
.hero {
  background: radial-gradient(120% 140% at 85% 0%, #2B3866 0%, var(--midnight) 55%, #0E1428 100%);
  color: #F5EEDC; border-radius: 18px; padding: 2.2rem 2.4rem 2rem; margin: .4rem 0 1.4rem;
  border: 1px solid rgba(201,150,43,.35);
}
.hero .eyebrow { color: var(--gold); text-transform: uppercase; letter-spacing: .18em; font-size: .78rem; font-weight: 600; }
.hero h1 { color: #FBF5E6 !important; font-size: 2.6rem; line-height: 1.1; margin: .35rem 0 .6rem; font-weight: 600; }
.hero p { color: #D9D3C4; font-size: 1.02rem; max-width: 640px; margin: 0; line-height: 1.55; }
.hero .rule { width: 56px; height: 2px; background: var(--gold); margin: 1rem 0 0; }

/* ---------- cards ---------- */
.panel { background: var(--paper); border: 1px solid var(--line); border-radius: 14px; padding: 1.2rem 1.4rem; }
[class*="st-key-verse-card"] {
  background: var(--paper); border: 1px solid var(--line); border-radius: 16px;
  padding: 1.4rem 1.6rem 1rem; box-shadow: 0 1px 0 rgba(20,27,51,.03), 0 8px 24px -18px rgba(20,27,51,.35);
}
.verse-head { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; flex-wrap: wrap; }
.verse-ref { font-family: 'Cormorant Garamond', serif; font-size: 1.55rem; font-weight: 700; color: var(--midnight); }
.verse-ref .rank { color: var(--gold-deep); font-size: 1rem; font-weight: 600; margin-right: .5rem; letter-spacing: .06em; }
.chips { display: flex; gap: .4rem; flex-wrap: wrap; }
.chip { font-size: .74rem; padding: .18rem .55rem; border-radius: 999px; background: #F3ECDC; color: #4A4330; border: 1px solid #E5D8B8; white-space: nowrap; }
.chip.gold { background: #F6E7C3; color: #6B4A0C; border-color: #E7CF95; }
.sanskrit { font-family: 'Noto Serif Devanagari', serif; font-size: 1.18rem; line-height: 1.9; color: #2A2F45; margin: .9rem 0 .3rem; white-space: pre-line; }
.translit { font-family: 'Cormorant Garamond', serif; font-style: italic; font-size: 1.12rem; color: var(--muted); white-space: pre-line; margin-bottom: .8rem; }
.label { font-size: .7rem; text-transform: uppercase; letter-spacing: .14em; color: var(--gold-deep); font-weight: 600; margin: .9rem 0 .25rem; }
.translation { font-family: 'Cormorant Garamond', serif; font-size: 1.32rem; line-height: 1.5; color: var(--ink); border-left: 3px solid var(--gold); padding-left: .9rem; }
.notice { font-size: .9rem; color: var(--muted); background: #F4EFE3; border-radius: 10px; padding: .6rem .8rem; }
.gen { background: #F5F1FA; border: 1px dashed #C9BEDF; border-radius: 12px; padding: .8rem 1rem; margin-top: .9rem; }
.gen .label { color: #5B4A86; margin-top: 0; }
.gen p { margin: .2rem 0 .5rem; font-size: .96rem; line-height: 1.55; color: #2C2A3A; }
.gen .provider { font-size: .72rem; color: #6F6890; }
.source { font-size: .76rem; color: var(--muted); margin-top: .35rem; }

/* ---------- emotion ---------- */
.emo-title { font-family: 'Cormorant Garamond', serif; font-size: 2rem; font-weight: 700; color: var(--midnight); line-height: 1; }
.emo-sub { color: var(--muted); font-size: .88rem; margin-top: .35rem; }
.bar-row { display: grid; grid-template-columns: 92px 1fr 46px; align-items: center; gap: .6rem; margin: .32rem 0; font-size: .86rem; }
.bar { height: 8px; border-radius: 99px; background: #ECE4D2; overflow: hidden; }
.bar > span { display: block; height: 100%; background: linear-gradient(90deg, var(--gold-deep), var(--gold)); border-radius: 99px; }
.bar-row.top .bar > span { background: linear-gradient(90deg, var(--midnight-2), #3B4C85); }
.badge { display: inline-block; font-size: .72rem; padding: .15rem .5rem; border-radius: 6px; font-weight: 600; letter-spacing: .03em; }
.badge.model { background: #E3E8F6; color: #24346B; }
.badge.fallback { background: #FBE7D3; color: #8A4A0B; }
.badge.user { background: #E5F1E6; color: #255A2C; }

.support { background: #FFF4F0; border: 1px solid #F0C8B8; border-left: 4px solid #C5543A; border-radius: 12px; padding: 1rem 1.2rem; color: #4A2219; }
.disclaimer { font-size: .8rem; color: var(--muted); text-align: center; margin: 2.2rem auto .6rem; max-width: 720px; line-height: 1.5; }

div.stButton > button { border-radius: 999px; }
button:focus-visible, [role="tab"]:focus-visible, [data-baseweb="select"]:focus-within, textarea:focus-visible {
  outline: 3px solid var(--gold) !important; outline-offset: 2px;
}
[data-testid="stBaseButton-primary"] { background: var(--midnight) !important; border-color: var(--midnight) !important; color: #FBF5E6 !important; }
[data-testid="stBaseButton-primary"]:hover { background: var(--midnight-2) !important; }
textarea { font-size: 1.02rem !important; line-height: 1.5 !important; }

@media (max-width: 640px) {
  .hero { padding: 1.5rem 1.2rem; border-radius: 14px; }
  .hero h1 { font-size: 1.9rem; }
  [class*="st-key-verse-card"] { padding: 1.1rem 1rem .8rem; }
  .verse-ref { font-size: 1.3rem; }
  .translation { font-size: 1.18rem; }
  .bar-row { grid-template-columns: 80px 1fr 40px; }
}
</style>
"""
