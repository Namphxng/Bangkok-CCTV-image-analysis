"""Bangkok CCTV dashboard, first version: after dark, traffic stays where trains and big malls meet.

Run from the project folder:  streamlit run dashboard/app.py   (theme: .streamlit/config.toml)
Three pages: the story (the summary), explore (map + one camera), details (checks, counting, data & limits).
Reads only small tables: data/derived/ (analysis/traffic_analysis.ipynb, section 9 for the evening finding;
dashboard/choose_sample_images/make_sample_list.py for the images;
image_processing/night_check/score_handcount.py for handcount_check.csv), data/cleaning_report.csv,
data/external/osm_points.parquet (stations and malls for the map, from scraping/osm.py) and dashboard/sample_images/.
Headline numbers are read from the notebook's outputs, never re-typed, so dashboard and notebook can't disagree.
"""
import itertools
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import features as F   # noqa: E402

IMG_DIR = Path(__file__).resolve().parent / 'sample_images'
BLUE, ORANGE, YELLOW, GRAY = '#2a78d6', '#eb6834', '#eda100', '#a3a29d'   # same as the analysis notebook
INK, MUTED, NIGHT = '#1f2430', '#6b7280', '#141b34'
GROUPS = {'Rail + big mall': ORANGE, 'Rail only': BLUE, 'Big mall only': YELLOW, 'Neither': GRAY}
SEQ = [[0, '#fde7d9'], [0.5, '#f08a4b'], [1, '#8f2d0a']]   # one-hue sequential (light -> dark orange)
DAY_H, NIGHT_H = 14, 20   # the photo pair: mid-afternoon vs after dark
# Story photos: two streets with similar midday traffic from the upper and lower end of their groups, picked because the
# difference is visible AND both frames were hand-counted (YOLO's errors here shrink the gap, never fake it); the strip
# beside them shows every camera, so the pick is out in the open. camera_id -> its hand-counted midday hour.
EXAMPLES = {'Rail + big mall': ('211', 13), 'Neither': ('1804', 16)}
PCT = lambda v: f'{v:.0%}'
NFC = lambda s: unicodedata.normalize('NFC', s)

# shortcut: CSS targets Streamlit's st-key-* and data-testid names, re-check after upgrading Streamlit
CSS = f"""<style>
.st-key-explore_photo {{max-width:520px;}}
[class*="st-key-card"] {{background:#fff; border-radius:18px; padding:18px 22px 14px;
                         box-shadow:0 1px 2px rgba(16,24,40,.05), 0 2px 8px rgba(16,24,40,.05);}}
div[data-testid="stMetric"] {{background:#fff;}}
[data-testid="stMainBlockContainer"] {{padding-top:4.5rem;}}
/* a card alone in a column fills the column, so cards side by side end level */
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:only-child {{flex:1 1 auto;}}
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:only-child > [class*="st-key-card"] {{height:100%;}}
.hero {{background:{NIGHT}; color:#fff; border-radius:22px; padding:30px 36px 28px;
        background-image:radial-gradient(circle at 88% 10%, rgba(235,104,52,.35), transparent 45%);}}
.hero-kicker {{font-size:.8rem; letter-spacing:.12em; text-transform:uppercase; color:#aab2d5;}}
.hero-title {{font-size:2.15rem; font-weight:800; line-height:1.15; margin:6px 0 22px; max-width:880px;}}
.hero-row {{display:flex; gap:56px; flex-wrap:wrap;}}
.hero-row b {{display:block; font-size:3.4rem; line-height:1; font-weight:800;}}
.hero-row b.hot {{color:#ff8a57;}}
.hero-row span {{display:block; margin-top:8px; color:#c9cfe6; font-size:.95rem; max-width:240px;}}
.strip {{background:#fff; border:1px solid #e2e5ea; border-radius:14px; padding:10px 18px; color:{MUTED}; font-size:.95rem;}}
.strip b {{color:{INK};}}
.card-title {{font-size:1.2rem; font-weight:700; color:{INK}; line-height:1.3;}}
.card-sub {{color:{MUTED}; font-size:.9rem; margin-top:2px;}}
.page-title {{font-size:2.1rem; font-weight:800; color:{INK};}}
.page-sub {{color:{MUTED}; font-size:1.05rem; margin-bottom:6px;}}
.check {{border-left:4px solid {ORANGE}; padding:2px 0 2px 14px;}}
.check-t {{font-weight:700; color:{INK}; font-size:1.02rem;}}
.check-x {{color:{MUTED}; font-size:.92rem; margin-top:2px;}}
.check-v {{font-size:1.9rem; font-weight:800; color:{INK}; line-height:1.2; margin-top:6px;}}
.acts {{display:flex; gap:32px; flex-wrap:wrap;}} .acts .act {{flex:1 1 240px;}}
.act {{display:flex; gap:14px; align-items:flex-start; margin:4px 0 18px;}}
.act-i {{font-size:1.6rem; line-height:1;}}
.act b {{font-size:1.08rem; color:{INK};}}
.act span {{display:block; color:{MUTED}; font-size:.92rem; margin-top:2px;}}
.row-label {{font-weight:700; font-size:.95rem; margin:4px 0 -6px;}}
.dot {{display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px;}}
</style>"""


@st.cache_data
def load():
    r = lambda name: pd.read_parquet(F.DERIVED / f'{name}.parquet')
    cs = r('camera_summary')
    cs['label'] = cs.camera_id + cs.road_name.map(lambda x: f' · {x}' if isinstance(x, str) else '')
    cs['place'] = cs.name.str.split('_').str[0]
    ev = r('camera_evening').merge(cs[['camera_id', 'label', 'place', 'mean_vehicles', 'cluster_name', 'n_images']],
                                   on='camera_id')
    return dict(cs=cs, ev=ev, hp=r('hourly_profile'), rel=r('hourly_relative'), an=r('anomalies'),
                rain=r('rain_effect'), pm=r('pm25_lag'), samples=r('sample_images'),
                model=pd.read_csv(F.DERIVED / 'evening_model.csv'), checks=pd.read_csv(F.DERIVED / 'evening_checks.csv'),
                hc=pd.read_csv(F.DERIVED / 'handcount_check.csv'),
                hand=pd.read_csv(F.DERIVED / 'handcount_images.csv').assign(rel_path=lambda d: d.rel_path.map(NFC))
                .set_index('rel_path').human, cleaning=pd.read_csv(F.DATA / 'cleaning_report.csv'),
                pts=pd.read_parquet(F.DATA / 'external' / 'osm_points.parquet'))


D = load()
cs, ev, hp, rel = D['cs'], D['ev'], D['hp'], D['rel']
GROUP_KEPT = ev.groupby('group').evening_kept.mean()
MAIN = D['model'][D['model'].model == 'main'].set_index('term')
HC = D['hc'].set_index(['slot', 'place'])
_clean = D['cleaning'].set_index('rule').images
N_DROPPED = _clean['TOTAL dropped']
N_FRAMES = N_DROPPED + _clean['kept']


# ---------- layout helpers ----------

_card_ids = itertools.count()


def card(title, sub=None):
    """A white card (styled by the st-key-card CSS above) with a title line."""
    c = st.container(key=f'card{next(_card_ids)}')
    c.html(f'<div class="card-title">{title}</div>' + (f'<div class="card-sub">{sub}</div>' if sub else ''))
    return c


def page_title(title, sub):
    st.html(f'<div class="page-title">{title}</div><div class="page-sub">{sub}</div>')


def check_tile(col, title, value, text):
    col.html(f'<div class="check"><div class="check-t">✓ {title}</div><div class="check-v">{value}</div>'
             f'<div class="check-x">{text}</div></div>')


def tile(col, label, value, note=None):
    col.metric(label, value, note, delta_color='off', delta_arrow='off', border=True)


# ---------- chart helpers ----------

def tidy(fig, title, x, y, height=380, legend=True):
    fig.update_layout(title=dict(text=title, x=0, xanchor='left', font_size=15), xaxis_title=x, yaxis_title=y, height=height,
                      margin=dict(l=10, r=10, t=50 if title else 30, b=10), legend_title_text='', showlegend=legend,
                      legend=dict(orientation='h', yanchor='bottom', y=1.0, xanchor='right', x=1),
                      paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='#fff', font=dict(color=INK))
    fig.update_xaxes(gridcolor='#eef0f3', zeroline=False)
    fig.update_yaxes(gridcolor='#eef0f3', zeroline=False)
    return fig


def shade_dark(fig):
    fig.add_vrect(x0=18.65, x1=20.5, fillcolor='rgba(20,27,52,0.10)', line_width=0, layer='below',
                  annotation_text='after dark', annotation_position='top left', annotation_font_size=11)
    fig.update_xaxes(dtick=2, range=[5.6, 20.4])
    return fig


_chart_ids = itertools.count()


def show(fig):   # unique key: helpers can draw the same chart on several pages
    st.plotly_chart(fig, width='stretch', key=f'chart{next(_chart_ids)}',
                    config={'scrollZoom': False, 'displayModeBar': False})


def two_by_two(d, near, mall, mall_label, height=330):
    """Mean evening_kept for near-rail x mall; near rail on the top row."""
    t = d.groupby([near.rename('near'), mall.rename('mall')]).evening_kept.agg(['mean', 'size'])
    t = t.reindex(pd.MultiIndex.from_product([[True, False], [False, True]]))   # empty cells stay NaN
    z = t['mean'].values.reshape(2, 2)
    n = t['size'].fillna(0).astype(int).values.reshape(2, 2)
    text = [[f'<b>{z[i, j]:.2f}</b><br>{n[i, j]} cameras' if n[i, j] else 'no cameras' for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(z=z, x=[f'no {mall_label}', mall_label], y=['near rail', 'far from rail'], text=text,
                               texttemplate='%{text}', textfont_size=17, colorscale=SEQ, zmin=0.3, zmax=0.8,
                               showscale=False, hoverinfo='skip', xgap=4, ygap=4))
    fig.update_yaxes(autorange='reversed')   # row 0 (near rail) on top
    return tidy(fig, 'Night-to-day ratio (19–20 h ÷ 10–16 h)', '', '', height=height, legend=False)


def hourly_groups(day_type, height=400):
    """Each group's hours as % of its own midday; names written at the line ends instead of a legend."""
    d = rel[rel.day_type == day_type].assign(pct=lambda x: x.rel * 100)
    fig = px.line(d, x='hour', y='pct', color='group', color_discrete_map=GROUPS, markers=True,
                  category_orders={'group': list(GROUPS)}, custom_data=['cameras'],
                  labels={'pct': '% of midday', 'hour': 'hour', 'group': ''})
    fig.update_traces(line_width=2.2, marker_size=5, opacity=0.75,
                      hovertemplate='%{x}:00 → %{y:.0f}% of midday (%{customdata[0]} cameras)')
    fig.update_traces(selector=dict(name='Rail + big mall'), line_width=4, marker_size=7, opacity=1)
    end = d[d.hour == d.hour.max()].sort_values('pct')
    y = end.pct.tolist()
    for i in range(1, len(y)):   # keep end labels at least 7 points apart so they don't overlap
        y[i] = max(y[i], y[i - 1] + 7)
    for (_, r), yy in zip(end.iterrows(), y):
        fig.add_annotation(x=r.hour, y=yy, text=f'<b>{r.group}</b>', xanchor='left', xshift=10, showarrow=False,
                           font=dict(color=GROUPS[r.group] if r.group != 'Neither' else '#77756f', size=12))
    fig.add_hline(y=100, line_dash='dot', line_color=GRAY)
    fig.update_layout(hovermode='x unified')
    fig = shade_dark(tidy(fig, '', 'Hour of day', '% of the camera\'s own midday', height=height, legend=False))
    fig.update_layout(margin=dict(r=120))
    return fig


def hook_fig(height=250):
    near = cs.sort_values('mean_vehicles', ascending=False).dist_station_m.lt(600).reset_index(drop=True)
    d = pd.DataFrame({'cameras': ['Busiest 5', 'Busiest 20', 'All 100'],
                      'share': [near[:5].mean(), near[:20].mean(), near.mean()]})
    fig = px.bar(d, x='cameras', y='share', text=d.share.map(PCT),
                 color=d.cameras.eq('Busiest 5').map({True: 'hook', False: 'rest'}),
                 color_discrete_map={'hook': ORANGE, 'rest': GRAY})
    fig.update_yaxes(tickformat='.0%', range=[0, 1.15], showticklabels=False, showgrid=False)
    fig.update_traces(textposition='outside', width=0.55)
    return tidy(fig, '', '', 'within 600 m of a station', height=height, legend=False)


def kept_strip(marked, height=320):
    """Every camera's share kept after dark, one row per group; group average as a bar, marked cameras circled."""
    fig = go.Figure()
    jitter = np.random.default_rng(0)
    rows = len(marked)
    for i, (g, cid) in enumerate(marked.items()):
        y0 = rows - 1 - i   # first group on top
        s = ev[ev.group == g]
        fig.add_scatter(x=s.evening_kept, y=y0 + jitter.uniform(-0.15, 0.15, len(s)), mode='markers', text=s.label,
                        marker=dict(color=GROUPS[g], size=9, opacity=0.6, line=dict(width=1, color='white')),
                        hovertemplate='%{text}: keeps %{x:.0%}<extra></extra>', showlegend=False)
        fig.add_scatter(x=[GROUP_KEPT[g]], y=[y0], mode='markers', hoverinfo='skip', showlegend=False,
                        marker=dict(symbol='line-ns', size=30, color=INK, line=dict(width=4, color=INK)))
        fig.add_annotation(x=GROUP_KEPT[g], y=y0 + 0.3, text=f'<b>average {GROUP_KEPT[g]:.0%}</b>', showarrow=False,
                           yanchor='bottom', font=dict(color=INK, size=12))
        one = s[s.camera_id == cid]
        fig.add_scatter(x=one.evening_kept, y=[y0], mode='markers', hoverinfo='skip', showlegend=False,
                        marker=dict(symbol='circle-open', size=20, color=INK, line=dict(width=2.5, color=INK)))
    fig.update_yaxes(tickvals=list(range(rows)), ticktext=list(marked)[::-1], range=[-0.5, rows - 0.05], showgrid=False)
    fig.update_xaxes(tickformat='.0%', range=[0, 1.42])
    return tidy(fig, 'Every camera: share of midday traffic kept at 19–20 h (circled = the photos on the right)', '', '',
                height=height, legend=False)


def camera_rel(cid):
    """This camera's weekday hours as a share of its own midday, the notebook's formula."""
    one = hp[(hp.camera_id == cid) & (hp.day_type == 'weekday')]
    return one.assign(pct=one.n_vehicles / ev.set_index('camera_id').midday[cid] * 100)


def camera_vs_group(cid, height=330):
    row = ev.set_index('camera_id').loc[cid]
    g = rel[(rel.day_type == 'weekday') & (rel.group == row.group)]
    fig = go.Figure()
    fig.add_scatter(x=g.hour, y=g.rel * 100, name=f'{row.group} average', line=dict(color=GRAY, width=2, dash='dot'))
    c = camera_rel(cid)
    fig.add_scatter(x=c.hour, y=c.pct, name='this camera', mode='lines+markers', line=dict(color=GROUPS[row.group], width=3))
    fig.add_hline(y=100, line_dash='dot', line_color=GRAY)
    return shade_dark(tidy(fig, '', 'Hour of day', '% of own 10–16 h', height=height))


# ---------- images ----------

def img_path(p):
    for form in ('NFC', 'NFD'):   # zip tools may store Thai names in either Unicode form
        q = IMG_DIR / unicodedata.normalize(form, p)
        if q.exists():
            return q


def draw(row, scale=2):
    p = img_path(row.sample_path)
    if p is None:
        return None
    im = Image.open(p).convert('RGB')
    im = im.resize((im.width * scale, im.height * scale))
    dr = ImageDraw.Draw(im)
    for cls, _conf, x1, y1, x2, y2 in json.loads(row.boxes if isinstance(row.boxes, str) and row.boxes else '[]'):
        if cls in F.VEH_TYPES:   # one colour: vehicle type is not analysed
            dr.rectangle([x1 * scale, y1 * scale, x2 * scale, y2 * scale], outline=ORANGE, width=3)
    return im


def sample(cid, hour):
    s = D['samples']
    row = s[(s.camera_id == cid) & (s.kind == 'hourly') & (s.hour == hour)]
    return None if row.empty else row.iloc[0]


def show_image(cid, hour, label, width='stretch'):
    row = sample(cid, hour)
    im = None if row is None else draw(row)
    if im is None:
        st.info(f'No sample image at {hour:02d}:00.')
    else:
        hand = D['hand'].get(NFC(row.rel_path))
        st.image(im, width=width, caption=f'{label} · {row.timestamp:%a %d %b %H:%M} · YOLO {row.n_vehicles} vehicles'
                 + (f' · hand count {hand:.0f}' if hand is not None else ''))


def typical_camera(group):
    """The camera nearest its group's median evening_kept that has both photos."""
    d = ev[ev.group == group]
    d = d[[sample(c, DAY_H) is not None and sample(c, NIGHT_H) is not None for c in d.camera_id]]
    return d.loc[(d.evening_kept - d.evening_kept.median()).abs().idxmin(), 'camera_id']


def camera_picker(group, key, default=None):
    d = ev[ev.group == group].sort_values('evening_kept', ascending=False)
    labels = d.set_index('camera_id')
    ids = d.camera_id.tolist()
    return st.selectbox(f'{group} camera', ids, index=ids.index(default or typical_camera(group)), key=key,
                        format_func=lambda c: f'{labels.loc[c, "label"]} — night-to-day {labels.loc[c, "evening_kept"]:.2f}')


# ---------- page 1: the story ----------

def story():
    hot, cold = GROUP_KEPT['Rail + big mall'], GROUP_KEPT['Neither']
    st.html(f"""<div class="hero">
      <div class="hero-kicker">Bangkok CCTV · weekday evenings</div>
      <div class="hero-title">After dark, Bangkok's traffic stays where trains and big malls meet</div>
      <div class="hero-row">
        <div><b class="hot">{hot:.0%}</b><span>of midday traffic still on the road at 19–20 h near a rail station
             <i>and</i> a big mall</span></div>
        <div><b>{cold:.0%}</b><span>near neither</span></div>
        <div><b>×{hot / cold:.1f}</b><span>as much of the day's traffic kept after dark</span></div>
      </div></div>""")
    st.html(f'<div class="strip"><b>{N_FRAMES:,}</b> CCTV frames · <b>{len(cs)}</b> BMA cameras · <b>25–31 Aug 2026</b>, '
            '06:00–21:00 · vehicles counted by YOLO · stations and malls from OpenStreetMap</div>')

    a, b = st.columns([1.3, 1], gap='medium')
    with b, card(f'See it: two equally busy streets, midday vs {NIGHT_H}:00',   # first: the strip on the left needs cids
                 'Clear examples, not typical ones (every camera is on the left) · orange boxes = vehicles YOLO counted'):
        with st.popover('Pick other cameras', icon=':material/tune:'):
            cids = {g: camera_picker(g, key=f'pair_{g}', default=EXAMPLES[g][0]) for g in EXAMPLES}
        kept = ev.set_index('camera_id')
        for g, cid in cids.items():
            st.html(f'<div class="row-label"><span class="dot" style="background:{GROUPS[g]}"></span>{g} · '
                    f'{kept.label[cid]} · keeps {kept.evening_kept[cid]:.0%}</div>')
            day_h = EXAMPLES[g][1] if cid == EXAMPLES[g][0] else DAY_H
            i, j = st.columns(2)
            with i:
                show_image(cid, day_h, f'{day_h}:00')
            with j:
                show_image(cid, NIGHT_H, f'{NIGHT_H}:00')
    with a, card('Traffic fades after dark everywhere, least near rail + big malls',
                 'Each line: traffic as % of the same cameras\' own midday (10–16 h)'):
        day = st.segmented_control('Days', ['weekday', 'weekend'], default='weekday', key='story_days',
                                   format_func=lambda d: d.capitalize() + 's', label_visibility='collapsed') or 'weekday'
        show(hourly_groups(day, height=520))
        show(kept_strip(cids))

    ch = D['checks']
    night = HC.loc['night_over_midday', 'found']
    with card('Is it real? We tried to break it', 'Three ways the result could have been an illusion'):
        t = st.columns(3, gap='large')
        check_tile(t[0], 'Not just big roads',
                   f"+{MAIN.coef['near_rail'] * 100:.0f} / +{MAIN.coef['big_mall'] * 100:.0f} pts",
                   'from a station / a big mall, on the same type of road')
        check_tile(t[1], 'Not YOLO missing cars in the dark',
                   f"{night['near rail']:.2f} vs {night['far from rail']:.2f}",
                   f"YOLO's night detection, near rail vs far: the same (hand count of {int(HC.loc[('all', 'all'), 'n'])} images)")
        check_tile(t[2], 'Holds when we change the rules',
                   f"{(ch.p < 0.05).sum()} of {len(ch)}",
                   'other definitions still significant; all point the same way')
        st.page_link(PAGES['details'], label='See every check', icon=':material/arrow_forward:')

    with card('So what?'):
        st.html(f"""<div class="acts">
          <div class="act"><div class="act-i">🌃</div><div><b>Evening destinations, not commuter routes</b>
            <span>Little morning rush, the biggest evening rush, traffic that stays.</span></div></div>
          <div class="act"><div class="act-i">🚦</div><div><b>Act here after 19:00</b>
            <span>Signal timing, pick-up space and enforcement at station + mall junctions (Explore map).</span></div></div>
          <div class="act"><div class="act-i">⚠️</div><div><b>A pattern, not proof of cause</b>
            <span>One week, {len(cs)} cameras.</span></div></div></div>""")


# ---------- page 2: explore ----------

def day_night_map(group, night, height=520):
    """Every camera at midday or at 19-20 h; dot area = vehicles per frame on one scale for both maps, the chosen group in orange."""
    pad = 0.01
    pts = D['pts']
    stations = pts[(pts.kind == 'station') & pts.lat.between(ev.lat.min() - pad, ev.lat.max() + pad)
                   & pts.lon.between(ev.lon.min() - pad, ev.lon.max() + pad)]
    size = 3 + 30 * np.sqrt((ev.evening if night else ev.midday) / ev.midday.max())   # area ~ vehicles
    fig = go.Figure()
    fig.add_scattermap(lat=stations.lat, lon=stations.lon, mode='markers', name='rail station', text=stations.name,
                       marker=dict(size=4, color='#59618a' if night else '#b8bcc6'), hovertemplate='%{text}<extra>station</extra>')
    hot = ev.group == group
    for mask, color, opacity, name in [(~hot, GRAY, 0.5, 'other cameras'), (hot, ORANGE, 0.95, group)]:
        s = ev[mask]
        fig.add_scattermap(lat=s.lat, lon=s.lon, mode='markers', name=name, text=s.label,
                           customdata=np.c_[s.midday, s.evening, s.evening_kept],
                           marker=dict(size=size[mask], color=color, opacity=opacity),
                           hovertemplate='%{text}<br>%{customdata[0]:.1f} → %{customdata[1]:.1f} vehicles per frame, midday → night'
                                         '<br>night-to-day ratio %{customdata[2]:.2f}<extra></extra>')
    title = 'NIGHT · 19–20 h' if night else 'MIDDAY · 10–16 h'
    fig.update_layout(map=dict(style='carto-darkmatter' if night else 'carto-positron', **F.map_view(ev.lat, ev.lon, height_px=height)),
                      height=height, margin=dict(l=0, r=0, t=34, b=0), paper_bgcolor='rgba(0,0,0,0)', showlegend=not night,
                      title=dict(text=f'<b>{title}</b>', x=0, font=dict(size=13, color=INK)),
                      legend=dict(orientation='h', yanchor='bottom', y=1.0, xanchor='right', x=1, bgcolor='rgba(0,0,0,0)'))
    return fig


def circle(lat, lon, r_m):
    t = np.linspace(0, 2 * np.pi, 73)
    return lat + r_m / 111_195 * np.sin(t), lon + r_m / (111_195 * np.cos(np.radians(lat))) * np.cos(t)


def camera_locator(cid, height=520):
    """The chosen camera and what decides its group: rail stations within 500 m, big malls within 1 km (named when inside)."""
    row = ev.set_index('camera_id').loc[cid]
    pts = D['pts']
    m = np.hypot((pts.lat - row.lat) * 111_195, (pts.lon - row.lon) * 111_195 * np.cos(np.radians(row.lat)))   # straight-line metres
    fig = go.Figure()
    for r, color, name in [(F.NEAR_RAIL_M, BLUE, f'{F.NEAR_RAIL_M} m: rail station range'), (1000, YELLOW, '1 km: big mall range')]:
        la, lo = circle(row.lat, row.lon, r)
        fig.add_scattermap(lat=la, lon=lo, mode='lines', line=dict(color=color, width=2), name=name, hoverinfo='skip')
    for kind, limit, color, name in [('station', F.NEAR_RAIL_M, BLUE, 'rail station'), ('mall', 1000, YELLOW, 'big mall (≥ 1 ha)')]:
        s = pts[(pts.kind == kind) & (m <= 2500) & (pts.large | (kind == 'station'))]
        inside = (m[s.index] <= limit).to_numpy()
        fig.add_scattermap(lat=s.lat, lon=s.lon, mode='markers+text', name=name, text=np.where(inside, s['name'], ''),
                           textposition='top right', textfont=dict(size=12, color=INK), marker=dict(size=np.where(inside, 14, 7), color=color),
                           customdata=np.c_[s['name'].to_numpy(dtype=object), m[s.index]],
                           hovertemplate='%{customdata[0]} · %{customdata[1]:,.0f} m away<extra></extra>')
    fig.add_scattermap(lat=[row.lat], lon=[row.lon], mode='markers+text', text=['this camera'], textposition='top center',
                       marker=dict(size=18, color=INK), textfont=dict(size=13, color=INK), name='camera', hoverinfo='skip')
    fig.update_layout(map=dict(style='carto-positron', center=dict(lat=row.lat, lon=row.lon), zoom=14), height=height,
                      margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor='rgba(0,0,0,0)',
                      legend=dict(orientation='h', yanchor='bottom', y=1.0, x=0, bgcolor='rgba(0,0,0,0)'))
    return fig


def explore():
    page_title('Explore the cameras', 'Pick any camera: its night-to-day ratio (19–20 h ÷ 10–16 h traffic), and what the street looks like.')
    a, b, _ = st.columns([1, 1, 1.4], gap='medium')   # narrow picker and filter side by side, rest left empty
    RAIL, MALL = 'Rail station ≤ 500 m', 'Big mall ≤ 1 km'
    near = b.pills('Cameras near (none selected = neither)', [RAIL, MALL], selection_mode='multi', default=[RAIL, MALL], key='ex_near')
    groups = [{(True, True): 'Rail + big mall', (True, False): 'Rail only', (False, True): 'Big mall only',
               (False, False): 'Neither'}[(RAIL in near, MALL in near)]]
    d = ev[ev.group.isin(groups)]
    opts = d.sort_values('evening_kept', ascending=False)
    lab = opts.set_index('camera_id')
    ids = opts.camera_id.tolist()
    first = typical_camera('Rail + big mall' if 'Rail + big mall' in groups else groups[0])   # not the outlier at the top
    cid = a.selectbox('Camera', ids, index=ids.index(first) if first in ids else 0,
                      key=f'ex_camera_{"-".join(groups)}',   # new list of cameras -> fresh box, never a stale choice
                      format_func=lambda c: lab.loc[c, 'label'])
    row = lab.loc[cid]

    k = st.columns(4)
    tile(k[0], 'Night-to-day ratio', f'{row.evening_kept:.2f}', f'{row.group} average {GROUP_KEPT[row.group]:.2f}')
    tile(k[1], 'Midday traffic', f'{row.midday:.1f}', 'vehicles per frame')
    tile(k[2], 'Nearest station', f'{row.dist_station_m:,.0f} m', row.nearest_station)
    tile(k[3], 'Big malls within 1 km', f'{row.n_large_mall_1km}', f'{row.n_mall_1km} malls of any size')
    road = f"{row.road_class} road" + (f" ({row.road_name})" if isinstance(row.road_name, str) else '')
    warn = ' · ⚠ location is a manual estimate' if row.coord_source == 'manual_estimate' else ''
    st.html(f'<div class="strip"><span class="dot" style="background:{GROUPS[row.group]}"></span><b>{row.group}</b> · '
            f'{row.place} · {road} · {row.cluster_name} · {row.n_images:,} frames{warn}</div>')

    n = row.n_large_mall_1km
    a, b = st.columns([2, 1], gap='medium')
    with a, card('Where this camera is',
                 'Blue ring = 500 m (a rail station inside counts as near rail); yellow ring = 1 km '
                 '(a mall with an OSM outline ≥ 1 ha inside counts as a big mall).<br>'
                 f'It counts as "{row.group}": {row.nearest_station} station is {row.dist_station_m:,.0f} m away and '
                 f'{n} big mall{" is" if n == 1 else "s are"} within 1 km. Named places are inside their ring.'):
        show(camera_locator(cid, height=520))   # about the photo card's height (photo fixed at 520 px wide)
    with b, card('Street view', 'A typical weekday frame at the chosen hour; orange boxes = vehicles YOLO counted.'):
        h = st.select_slider('Hour (a typical weekday frame)', F.HOURS, value=NIGHT_H, key=f'hour_{cid}')
        with st.container(key='explore_photo'):   # fills the column, capped by CSS so it never outgrows the map
            show_image(cid, h, f'{h:02d}:00')
    avg = GROUP_KEPT[row.group]
    with card('This camera vs its group',
              f"Weekday vehicles per frame by hour ÷ its own midday (10–16 h), against the {row.group} average.<br>"
              f'Night-to-day ratio {row.evening_kept:.2f}, {"above" if row.evening_kept > avg else "below"} the {row.group} '
              f'average of {avg:.2f}.'):
        show(camera_vs_group(cid, height=360))

    an = D['an'][D['an'].camera_id == cid]
    with st.expander(f'Unusual moments at this camera ({len(an)})'):
        st.caption('Images ≥ 3 standard deviations from this camera\'s usual count at that hour.')
        st.dataframe(an[['timestamp', 'n_vehicles', 'expected', 'z']], hide_index=True, width='stretch',
                     column_config={'expected': st.column_config.NumberColumn('usual', format='%.1f'),
                                    'z': st.column_config.NumberColumn('z', format='%.1f')})


# ---------- page 3: details ----------

def checks_tab():
    st.caption('Change the definitions and watch whether the gap survives. Recomputed live from the per-camera table; '
               'the regression is the notebook\'s (section 9c).')
    c = st.columns([1, 1, 1])
    dist = c[0].segmented_control('Near rail means a station within', [300, 500, 800], default=500,
                                  format_func=lambda m: f'{m} m', key='rb_dist') or 500
    mall_def = c[1].segmented_control('Mall means', ['big mall (≥ 1 ha)', 'any mall'], default='big mall (≥ 1 ha)', key='rb_mall') \
        or 'big mall (≥ 1 ha)'
    exact = c[2].toggle('Only cameras with exact BMA coordinates', key='rb_exact')
    d = ev[ev.coord_source.str.startswith('bma')] if exact else ev
    near = d.dist_station_m < dist
    mall = d.big_mall if mall_def.startswith('big') else d.any_mall
    mall_label = 'big mall' if mall_def.startswith('big') else 'any mall'

    def gap(mask):
        a, b = d.evening_kept[mask], d.evening_kept[~mask]
        return a.mean(), b.mean(), mannwhitneyu(a, b).pvalue

    k = st.columns(3)
    for col, mask, name in [(k[0], near, f'Station within {dist} m'), (k[1], mall, f'{mall_label.capitalize()} within 1 km')]:
        a_, b_, p = gap(mask)
        col.metric(name, f'{a_:.0%} vs {b_:.0%}', f'p = {p:.3f} ' + ('✓ significant' if p < 0.05 else '✗ not significant at 5 %'),
                   delta_color='normal' if p < 0.05 else 'off', delta_arrow='off', border=True)
    tile(k[2], 'Cameras in this view', len(d), f'{near.sum()} near rail · {mall.sum()} near a mall')

    a, b = st.columns(2, gap='medium')
    with a, card('Rail and malls add up'):
        show(two_by_two(d, near, mall, mall_label))
    with b, card('The closer the station, the more traffic stays'):
        x = d.dist_station_m / 1000
        fig = go.Figure()
        for flag, color, name in [(True, ORANGE, f'{mall_label} within 1 km'), (False, GRAY, f'no {mall_label}')]:
            s = d[mall == flag]
            fig.add_scatter(x=s.dist_station_m / 1000, y=s.evening_kept, mode='markers', name=name, text=s.label,
                            marker=dict(color=color, size=9, line=dict(width=1, color='white')),
                            hovertemplate='%{text}<br>%{x:.2f} km · keeps %{y:.0%}<extra></extra>')
            if len(s) > 2:
                slope, icpt = np.polyfit(s.dist_station_m / 1000, s.evening_kept, 1)
                xs = np.array([0, x.max()])
                fig.add_scatter(x=xs, y=icpt + slope * xs, mode='lines', line=dict(color=color, width=2), showlegend=False,
                                hoverinfo='skip')
        fig.add_vline(x=dist / 1000, line_dash='dot', line_color=BLUE, annotation_text=f'{dist} m', annotation_font_size=11)
        fig.update_yaxes(tickformat='.0%')
        slope_km = D['model'].query("model == 'distance in km' and term == 'station_km'").coef.item()
        show(tidy(fig, f'Every km further from a station: {abs(slope_km) * 100:.0f} pts less kept', 'Distance to nearest station (km)',
                  'Kept after dark', height=330))

    a, b = st.columns(2, gap='medium')
    with a, card('Big roads don\'t explain it', 'Effect on share kept after dark, all three together (95% CI)'):
        model_name = 'main' if mall_label == 'big mall' else 'any mall'
        m = D['model'][D['model'].model == model_name].iloc[::-1]
        names = {'near_rail': 'station within 500 m', 'big_mall': 'big mall within 1 km', 'any_mall': 'any mall within 1 km',
                 'primary': 'primary or trunk road'}
        fig = go.Figure(go.Scatter(x=m.coef * 100, y=m.term.map(names), mode='markers',
                                   marker=dict(size=12, color=[GRAY if p >= 0.05 else ORANGE for p in m.p]),
                                   error_x=dict(type='data', symmetric=False, array=(m.ci_hi - m.coef) * 100,
                                                arrayminus=(m.coef - m.ci_lo) * 100, color=GRAY, thickness=2),
                                   customdata=m.p, hovertemplate='%{y}: %{x:+.1f} pts (p = %{customdata:.3f})<extra></extra>'))
        fig.add_vline(x=0, line_color=GRAY)
        show(tidy(fig, '', 'Percentage points', '', height=280, legend=False))
        st.caption(f'Linear regression, one row per camera, robust (HC3) errors, n = {int(m.n.iloc[0])}, '
                   f'R² = {m.r2.iloc[0]:.2f}. Fixed at 500 m and all cameras: the notebook\'s model, not the controls above.')
    with b, card('It isn\'t YOLO missing cars in the dark',
                 f"Hand count of {int(HC.loc[('all', 'all'), 'n'])} images, without YOLO's boxes"):
        m = st.columns(3)
        for col, place in zip(m, ['near rail', 'far from rail']):
            tile(col, f'Found at 19–20 h, {place}', PCT(HC.loc[('19-20 h', place), 'found']),
                 f"{PCT(HC.loc[('midday 10-16 h', place), 'found'])} at midday")
        night = HC.loc['night_over_midday', 'found']
        tile(m[2], 'Night ÷ midday', f"{night['near rail']:.2f} vs {night['far from rail']:.2f}", 'near vs far: the same')
        lit = ev.groupby('near_rail').evening_brightness.mean()
        st.caption(f"Each camera's evening is compared with its own midday, so a miss rate that is the same near and far "
                   f"cancels out: the true share kept is about ×{1 / night['all']:.1f} what's shown for every camera, so the gap "
                   f"stays. Near-rail and far streets are also equally bright at 19–20 h ({lit[True]:.0f} vs {lit[False]:.0f} of 255).")

    with card('Checks from the notebook (section 9d)'):
        ch = D['checks'].assign(near=lambda d: d.near * 100, far=lambda d: d.far * 100)
        st.dataframe(ch, hide_index=True, width='stretch', column_config={
            'check': 'Check', 'cameras_near': st.column_config.NumberColumn('Cameras near rail', format='%d'),
            'near': st.column_config.NumberColumn('Kept, near rail', format='%.0f%%'),
            'far': st.column_config.NumberColumn('Kept, far', format='%.0f%%'),
            'p': st.column_config.NumberColumn('Mann–Whitney p', format='%.3f')})

    with card('What made no difference'):
        rain = D['rain'].set_index('rain_bin').effect.drop('dry (0 mm)').abs().max()
        dry = D['pm']['dry hours only'].abs().max()
        school = ev.n_school_500m > 0
        p_school = mannwhitneyu(ev.evening_kept[school], ev.evening_kept[~school]).pvalue
        rho_vol, p_vol = spearmanr(cs.dist_station_m, cs.mean_vehicles)
        k = st.columns(4)
        tile(k[0], 'Rain', f'±{rain:.1%}', 'traffic vs usual in rainy hours')
        tile(k[1], 'PM2.5', f'|r| ≤ {dry:.2f}', 'traffic vs PM2.5 0–3 h later, dry hours')
        tile(k[2], 'Schools within 500 m', f'p = {p_school:.2f}', 'no change in share kept after dark')
        tile(k[3], 'Total volume vs rail', f'ρ = {rho_vol:.2f}', f'p = {p_vol:.2f}: rail doesn\'t predict how busy')

    with card('Myth: “the busiest cameras are next to rail”',
              'True for the busiest 5 only. Widen to 20 and it\'s about average: big roads, not trains.'):
        show(hook_fig())


def counting_tab():
    with card('From camera images to one number per street'):
        st.graphviz_chart(f"""digraph {{ rankdir=LR; bgcolor="transparent";
            node [shape=box style="rounded,filled" fillcolor="#f3f4f7" color="#c9ccd2" fontname="Helvetica" fontsize=11];
            img [label="{N_FRAMES:,} CCTV images\\n{len(cs)} cameras, 7 days"]; clean [label="Cleaning\\n{N_DROPPED:,} bad frames dropped"];
            yolo [label="YOLO11m, tuned\\nvehicles per image"]; osm [label="OpenStreetMap\\nstations, big malls, roads"];
            wx [label="Open-Meteo\\nrain, PM2.5"]; join [label="One row per image\\n53 columns"];
            an [label="Analysis notebook\\nsection 9: evening"]; dash [label="This dashboard" fillcolor="#fde7d9"];
            img -> clean -> yolo -> join; osm -> join; wx -> join; join -> an -> dash; }}""")
    a, b = st.columns([1.2, 1], gap='medium')
    with a, card('How well YOLO counts', 'Vehicles YOLO found ÷ vehicles a person counted in the same image'):
        hc = D['hc'][D['hc'].slot != 'night_over_midday']
        fig = px.bar(hc, x='slot', y='found', color='place', barmode='group', text=hc.found.map(PCT),
                     color_discrete_map={'all': '#d9dce2', 'near rail': ORANGE, 'far from rail': GRAY},   # blue/yellow mean groups elsewhere
                     hover_data={'n': True, 'mae': ':.1f', 'corr': ':.2f', 'slot': False, 'place': False},
                     labels={'n': 'images', 'mae': 'mean error', 'corr': 'correlation', 'slot': '', 'place': ''})
        fig.add_hline(y=1, line_dash='dot', line_color=GRAY)
        fig.update_yaxes(tickformat='.0%', range=[0, 1.35])
        show(tidy(fig, '', '', 'YOLO ÷ hand count', height=330))
        st.caption(f"{int(HC.loc[('all', 'all'), 'n'])} images counted by a team member without seeing YOLO's boxes. "
                   f"Correlation {HC.loc[('all', 'all'), 'corr']:.2f}. YOLO counts high by day and low after dark, "
                   "by about the same amount near rail and far.")
    with b, card('What YOLO sees', 'A typical weekday frame at 20:00; orange boxes = vehicles counted'):
        show_image(typical_camera('Rail + big mall'), NIGHT_H, f'{NIGHT_H}:00')


def data_tab():
    a, b = st.columns(2, gap='medium')
    with a, card('Cleaning'):
        cl = D['cleaning']
        drop = cl[cl.rule.str.startswith('flag_')].assign(rule=lambda x: x.rule.str.removeprefix('flag_')
                                                          .map({'unreadable': 'unreadable', 'tiny': 'tiny file',
                                                                'black': 'black frame', 'blank': 'blank / no signal',
                                                                'frozen': 'frozen feed', 'dup_time': 'duplicate time'}))
        fig = px.bar(drop, x='images', y='rule', orientation='h', text='images', color_discrete_sequence=[GRAY])
        fig.update_yaxes(categoryorder='total ascending')
        show(tidy(fig, '', 'Images dropped by each rule', '', height=300, legend=False))
        tot = cl.set_index('rule')
        st.caption(f"Cleaning kept {tot.loc['kept', 'images']:,} images ({tot.loc['kept', 'pct']:.1f} %). "
                   "Frozen feeds were the main problem.")
    with b, card('Data sources'):
        st.dataframe(pd.DataFrame([
            ('BMA traffic cameras', 'images from the course', 'vehicle counts per image (YOLO)'),
            ('BMA Traffic website + Nominatim', 'scraped page, geocoding', 'camera locations (72 exact, 28 geocoded or estimated)'),
            ('OpenStreetMap (Overpass)', '3 API queries', 'stations, malls and their size, schools, road type'),
            ('Open-Meteo', 'API', 'hourly rain and temperature; CAMS PM2.5'),
        ], columns=['Source', 'How', 'Used for']), hide_index=True, width='stretch')

    with card('Limitations'):
        st.markdown(f"""
- **One week** (25–31 Aug 2026, one weekend), **06:00–21:00 only**, {len(cs)} cameras: association, not cause.
- **Counts run high by day and low after dark** (see *How we counted*), by the same amount near rail and far, so the comparison holds; absolute evening numbers are too low.
- **Vehicle type is not analysed**: the hand count checks totals only, and motorcycles a few pixels wide are often missed or mislabelled.
- **Big mall** = OpenStreetMap outline ≥ 1 ha, measured by its bounding box (can overstate a rotated building); malls mapped only as a point count as small.
- **Distances are straight lines**; 28 camera locations are geocoded or estimated.
- **Hand count**: one person, 160 images (1 unusable): the 100 validation images, half in low light, plus 60 from 20 cameras at 19 h, 20 h and midday.
""")


def details():
    page_title('Details', 'How we know, and what we can\'t say.')
    t = st.tabs(['Is it real?', 'How we counted', 'Data & limits'])
    with t[0]:
        checks_tab()
    with t[1]:
        counting_tab()
    with t[2]:
        data_tab()


PAGES = dict(story=st.Page(story, title='The story', icon=':material/nights_stay:', default=True),
             explore=st.Page(explore, title='Explore', icon=':material/map:', url_path='explore'),
             details=st.Page(details, title='Details', icon=':material/fact_check:', url_path='details'))
if __name__ == '__main__':   # app_v2.py imports this file for its helpers and Explore page without running this app
    st.set_page_config(page_title='Bangkok after dark', page_icon='🌃', layout='wide')
    st.html(CSS)
    st.navigation(list(PAGES.values()), position='top').run()
