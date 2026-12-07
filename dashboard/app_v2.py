"""Bangkok CCTV dashboard, proposal v2: graph-first. Every insight is a chart; card titles say what it shows, little other text.

Run from the project folder:  streamlit run dashboard/app_v2.py --server.port 8502
Reuses app.py's tables, helpers and its Explore page (importing app.py does not start that app).
Every number in a title is computed from the tables, never typed in.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app as A   # noqa: E402

F, D, ev, cs, hp = A.F, A.D, A.ev, A.cs, A.hp
GROUPS, GROUP_KEPT, card, show, tidy = A.GROUPS, A.GROUP_KEPT, A.card, A.show, A.tidy
ORANGE, GRAY, INK, BLUE = A.ORANGE, A.GRAY, A.INK, A.BLUE
LIGHT, DIM_TEXT = '#d9dce2', '#77756f'
NIGHT_SCALE = [[0, '#eef0f6'], [0.5, '#7b88b8'], [1, A.NIGHT]]
HOT = 'Rail + big mall'

st.set_page_config(page_title='Bangkok after dark · v2', page_icon='🌃', layout='wide')
st.html(A.CSS)
A._card_ids, A._chart_ids = itertools.count(), itertools.count()   # app.py's widget keys restart every run, as in app.py


def text_color(g):
    return DIM_TEXT if g == 'Neither' else GROUPS[g]


def end_labels(fig, ends, gap):
    """Write each line's name at its right end, nudged apart so they never overlap. ends: text -> (x, y, colour)."""
    items = sorted(ends.items(), key=lambda kv: kv[1][1])
    y = [v[1] for _, v in items]
    for i in range(1, len(y)):
        y[i] = max(y[i], y[i - 1] + gap)
    for (text, (x, _, color)), yy in zip(items, y):
        fig.add_annotation(x=x, y=yy, text=f'<b>{text}</b>', xanchor='left', xshift=12, showarrow=False, font=dict(color=color, size=12))


@st.cache_data
def week_table():
    e = pd.read_parquet(F.DERIVED / 'cctv_enriched.parquet', columns=['date', 'hour', 'congestion_idx'])
    t = e[e.hour.isin(F.HOURS)].groupby(['date', 'hour']).congestion_idx.agg(['mean', 'size'])
    t['mean'] = t['mean'].where(t['size'] >= t['size'].median() / 2)   # Thu 06-08: most cameras offline, leave blank
    w = t['mean'].unstack() * 100
    w.index = pd.to_datetime(w.index).strftime('%a %d')
    return w


# ---------- page 1: the finding ----------

def fingerprint_fig():
    order = ev.assign(o=ev.group.map({g: i for i, g in enumerate(GROUPS)})).sort_values(['o', 'evening_kept'], ascending=[True, False])
    wk = hp[hp.day_type == 'weekday'].pivot(index='camera_id', columns='hour', values='n_vehicles').reindex(order.camera_id)
    z = wk.div(order.set_index('camera_id').midday, axis=0) * 100
    assert len(z) == len(ev) and z.index.is_unique
    fig = go.Figure(go.Heatmap(z=z.values, x=z.columns, y=list(range(len(z))), colorscale=A.SEQ, zmin=30, zmax=130,
                               customdata=np.repeat(order.label.to_numpy(dtype=object)[:, None], z.shape[1], axis=1),
                               hovertemplate='%{customdata} · %{x}:00 → %{z:.0f}% of midday<extra></extra>',
                               colorbar=dict(title='% of<br>midday', thickness=10, len=0.5, ticksuffix='%')))
    start = 0
    for g, k in order.group.value_counts().reindex(list(GROUPS)).items():
        fig.add_annotation(x=0, xref='paper', xanchor='right', xshift=-10, y=start + (k - 1) / 2, showarrow=False, align='right',
                           text=f'<b>{g}</b><br>{k} cameras', font=dict(color=text_color(g), size=12))
        if start:
            fig.add_hline(y=start - 0.5, line=dict(color='white', width=5))
        start += k
    fig.add_shape(type='rect', x0=18.5, x1=20.5, y0=-0.5, y1=len(z) - 0.5, line=dict(color=INK, width=2))
    fig.add_annotation(x=19.5, y=-0.5, yanchor='bottom', text='<b>after dark</b>', showarrow=False)
    fig.update_yaxes(autorange='reversed', showticklabels=False, showgrid=False)
    fig.update_xaxes(dtick=2, showgrid=False)
    return tidy(fig, '', 'Hour of day (weekdays)', '', height=620, legend=False).update_layout(margin=dict(l=150))


def distance_fig():
    fig = go.Figure()
    ends = {}
    for flag, color, name in [(True, ORANGE, 'big mall within 1 km'), (False, GRAY, 'no big mall')]:
        s = ev[ev.big_mall == flag]
        km = s.dist_station_m / 1000
        fig.add_scatter(x=km, y=s.evening_kept, mode='markers', text=s.label,
                        marker=dict(color=color, size=9, opacity=0.75, line=dict(width=1, color='white')),
                        hovertemplate='%{text}<br>%{x:.2f} km · night-to-day ratio %{y:.2f}<extra></extra>')
        slope, icpt = np.polyfit(km, s.evening_kept, 1)
        xs = np.array([0, ev.dist_station_m.max() / 1000])
        fig.add_scatter(x=xs, y=icpt + slope * xs, mode='lines', line=dict(color=color, width=3), hoverinfo='skip')
        ends[name] = (xs[1], icpt + slope * xs[1], color)
    end_labels(fig, ends, gap=0.1)   # the two lines meet at the far right
    fig.add_vline(x=F.NEAR_RAIL_M / 1000, line_dash='dot', line_color=BLUE, annotation_text=f'{F.NEAR_RAIL_M} m',
                  annotation_font_size=11)
    fig = tidy(fig, '', 'Distance to the nearest rail station (km)', 'Night-to-day ratio', height=380, legend=False)
    return fig.update_layout(margin=dict(r=150))


def clusters_fig():
    t = pd.crosstab(ev.group, ev.cluster_name).reindex(list(GROUPS)[::-1])
    share = t['Evening peak'] / t.sum(axis=1)
    fig = go.Figure(go.Bar(y=t.index, x=share, orientation='h', marker_color=[ORANGE if g == HOT else LIGHT for g in t.index],
                           text=[f'<b>{e} of {n}</b>' for e, n in zip(t['Evening peak'], t.sum(axis=1))], textposition='outside',
                           hovertemplate='%{y}: %{x:.0%} of cameras have an evening-peak day<extra></extra>'))
    fig.update_xaxes(tickformat='.0%', range=[0, share.max() * 1.35])
    return tidy(fig, '', 'Share of cameras the clustering calls "evening peak"', '', height=380, legend=False)


def finding():
    hot, cold = GROUP_KEPT[HOT], GROUP_KEPT['Neither']
    A.page_title('Bangkok traffic, after dark', f'{len(cs)} BMA cameras · {A.N_FRAMES:,} frames · 25–31 Aug 2026, 06:00–21:00')
    a, b = st.columns([1.15, 1], gap='medium')
    at20 = A.rel[(A.rel.day_type == 'weekday') & (A.rel.hour == 20)].set_index('group').rel * 100
    rest20 = at20.drop(HOT)
    with a, card('Traffic through the day, by group',
                 "Weekday vehicles per frame at each hour ÷ the group's own midday (10–16 h) average.<br>"
                 f'Rail + big mall streets have the smallest morning rush and the biggest 17:00 peak, then fade least after dark: '
                 f'at 20:00 they still carry {at20[HOT]:.0f}% of midday traffic, the other groups {rest20.min():.0f}–{rest20.max():.0f}%.'):
        show(A.hourly_groups('weekday', height=400))
    with b, card('Night-to-day ratio, rail × big mall',
                 'Per camera: weekday vehicles at 19–20 h ÷ 10–16 h, then averaged over the cameras in each cell.<br>'
                 f"A station alone ({GROUP_KEPT['Rail only']:.2f}) or a big mall alone ({GROUP_KEPT['Big mall only']:.2f}) barely "
                 f'lifts it above neither ({cold:.2f}); together they reach {hot:.2f}.'):
        show(A.two_by_two(ev, ev.near_rail, ev.big_mall, 'big mall', height=400).update_layout(title_text=''))
    with card('Midday vs night, every camera',
              'Dot area = weekday vehicles per frame at 10–16 h (left) and 19–20 h (right), same scale on both maps; '
              'orange = rail + big mall.<br>'
              f'Grey dots shrink after dark while orange rail + big mall dots stay large: night-to-day ratio {hot:.2f} '
              f'against {ev[ev.group != HOT].evening_kept.mean():.2f} for all other cameras.'):
        for col, night in zip(st.columns(2, gap='small'), (False, True)):
            with col:
                show(A.day_night_map(HOT, night))
    with card("Every camera's day",
              "One row per camera, sorted by night-to-day ratio within its group; each cell = weekday vehicles at that hour "
              "as % of the camera's own midday (10–16 h).<br>"
              f"The boxed 19–20 h columns stay darkest in the rail + big mall rows ({ev.nlargest(10, 'evening_kept').group.eq(HOT).sum()} "
              f"of the 10 cameras with the highest ratio) and palest in the Neither rows "
              f"({ev.nsmallest(10, 'evening_kept').group.eq('Neither').sum()} of the 10 lowest)."):
        show(fingerprint_fig())
    km = D['model'].query("model == 'distance in km' and term == 'station_km'").coef.item()
    t = pd.crosstab(ev.group, ev.cluster_name)['Evening peak']
    a, b = st.columns(2, gap='medium')
    with a, card('Night-to-day ratio vs distance to rail',
                 'One dot per camera; lines = straight-line fit for cameras with and without a big mall within 1 km. '
                 'The per-km effect comes from the regression model.<br>'
                 f'Every km further from a station lowers the ratio by {abs(km):.2f}. Cameras with a big mall within 1 km '
                 'sit higher at almost every distance.'):
        show(distance_fig())
    with b, card('Evening-peak cameras, by group',
                 "K-means on each camera's hourly shape (traffic ÷ its own daily mean) split the cameras into "
                 '"daytime plateau" and "evening peak"; bars = share of each group in "evening peak".<br>'
                 f'The clustering never saw station or mall data, yet {t[HOT]} of its {t.sum()} evening-peak cameras are '
                 'rail + big mall.'):
        show(clusters_fig())


# ---------- page 2: Bangkok's week ----------

def week_fig():
    w = week_table()
    day, hour = w.stack().idxmax()
    fig = go.Figure(go.Heatmap(z=w.values, x=w.columns, y=w.index, colorscale=NIGHT_SCALE, xgap=3, ygap=3,
                               hovertemplate='%{y} %{x}:00 · %{z:.0f}% of the busy level<extra></extra>',
                               colorbar=dict(title='% of each<br>road\'s busy<br>level', thickness=10, ticksuffix='%')))
    fig.add_shape(type='rect', x0=hour - 0.5, x1=hour + 0.5, y0=list(w.index).index(day) - 0.5, y1=list(w.index).index(day) + 0.5,
                  line=dict(color=ORANGE, width=4))
    fig.update_yaxes(autorange='reversed', showgrid=False)
    fig.update_xaxes(dtick=1, showgrid=False)
    return tidy(fig, '', 'Hour of day', '', height=360, legend=False), day, hour


def rush_fig():
    n = cs.peak_hour.value_counts().reindex(F.HOURS, fill_value=0)
    fig = go.Figure(go.Bar(x=n.index, y=n.values, marker_color=[ORANGE if h == 17 else GRAY if h in (7, 8) else LIGHT for h in n.index],
                           text=n.values, textposition='outside', hovertemplate='%{y} cameras busiest at %{x}:00<extra></extra>'))
    fig.update_yaxes(visible=False, range=[0, n.max() * 1.2])
    return tidy(fig, '', 'Busiest hour of the day', '', height=320, legend=False).update_xaxes(dtick=1, showgrid=False), n


def shapes_fig():
    d = hp[hp.day_type == 'all'].merge(cs[['camera_id', 'cluster_name']]).groupby(['cluster_name', 'hour']).congestion_idx.mean() * 100
    k = cs.cluster_name.value_counts()
    fig = go.Figure()
    ends = {}
    for name, color in [('Daytime plateau', GRAY), ('Evening peak', ORANGE)]:
        s = d[name]
        fig.add_scatter(x=s.index, y=s.values, mode='lines', line=dict(color=color, width=4),
                        hovertemplate=f'{name} · %{{x}}:00 → %{{y:.0f}}%<extra></extra>')
        ends[f'{name} · {k[name]}'] = (s.index[-1], s.iloc[-1], color)
    end_labels(fig, ends, gap=6)
    fig = A.shade_dark(tidy(fig, '', 'Hour of day', "% of each road's busy level", height=320, legend=False))
    return fig.update_layout(margin=dict(r=150)), k


def no_effect_fig(x, y, band, fmt, xlabel):
    fig = go.Figure(go.Bar(x=x, y=y, marker_color=GRAY, text=[fmt(v) for v in y], textposition='outside'))
    fig.add_hrect(y0=-band, y1=band, fillcolor='rgba(42,120,214,0.08)', line_width=0, layer='below',
                  annotation_text='no real effect', annotation_position='top left', annotation_font=dict(size=11, color=BLUE))
    fig.add_hline(y=0, line_color=GRAY)
    fig.update_yaxes(range=[-band * 2.2, band * 2.2], showticklabels=False)
    return tidy(fig, '', xlabel, '', height=260, legend=False)


def week():
    A.page_title("Bangkok's week", 'When the city is busy, and what does not change it')
    fig, day, hour = week_fig()
    with card('Traffic by day and hour',
              "Busy level = vehicles in a frame ÷ that camera's busiest 5% of frames, averaged over all cameras.<br>"
              f'{day} {hour}:00 is the busiest hour of the week. Saturday and Sunday mornings stay quiet: no morning rush. '
              'Blank cells: most cameras offline.'):
        show(fig)
    rush, n = rush_fig()
    shapes, k = shapes_fig()
    a, b = st.columns(2, gap='medium')
    with a, card('Busiest hour, per camera',
                 "Each camera's hour with the most vehicles per frame (all days); bars count cameras.<br>"
                 f'{n[17]} roads peak at 17:00 against {n[[7, 8]].sum()} in the 07–08 morning rush: the evening rush is bigger.'):
        show(rush)
    with b, card('The two road types',
                 "Average busy level by hour for each k-means cluster (all days).<br>"
                 f'{k["Daytime plateau"]} roads hold a flat level all day; {k["Evening peak"]} build up to a 17:00 peak and stay '
                 'busier after dark.'):
        show(shapes)
    rain = D['rain'].set_index('rain_bin').effect
    pm = D['pm'].set_index('lead')['dry hours only']
    a, b = st.columns(2, gap='medium')
    with a, card('Rain vs traffic',
                 'Vehicles ÷ the usual for that camera, hour and day type − 1, pooled by rain in the hour (Open-Meteo); '
                 'blue band = ±5%.<br>'
                 f'Rain changes traffic by {rain.abs().max():.1%} at most, well inside the no-effect band.'):
        show(no_effect_fig([s.split(' (')[0] for s in rain.index], rain.values, 0.05, lambda v: f'{v:+.1%}', 'Rain in that hour'))
    with b, card('PM2.5 vs traffic',
                 'Correlation r between traffic in an hour and PM2.5 (CAMS model) 0–3 h later, dry hours only; '
                 'blue band = |r| < 0.1.<br>'
                 f'Every correlation is |r| ≤ {pm.abs().max():.2f}: traffic does not predict later PM2.5.'):
        show(no_effect_fig(pm.index, pm.values, 0.1, lambda v: f'{v:+.2f}', 'PM2.5 this many hours later'))


st.navigation([st.Page(finding, title='The finding', icon=':material/nights_stay:', default=True),
               st.Page(week, title="Bangkok's week", icon=':material/calendar_month:', url_path='week'),
               st.Page(A.explore, title='Explore', icon=':material/map:', url_path='explore')], position='top').run()
