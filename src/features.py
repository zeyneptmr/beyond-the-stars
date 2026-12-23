"""Causal text/temporal features; automatic signals are not factual labels."""
import re
from collections import Counter

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from .data import norm, normalized_id, require

TOPICS = {
    'durability': r'kırıl|kırık|bozul|bozuk|dayanıksız|yırtıl|sökül',
    'fit': r'beden|dar geldi|küçük geldi|büyük geldi|kalıp',
    'quality': r'kalitesiz|defolu|çalışmıyor|çalışmadı|sahte|orijinal değil',
    'wrong_missing': r'eksik|yanlış ürün|farklı ürün',
    'packaging': r'paket|ambalaj',
    'shipping': r'kargo|teslimat|teslim',
    'seller': r'satıcı|iletişim|müşteri hizmet',
}
NEGATIVE = r'kötü|berbat|memnun değil|beğenmedim|sorun|şikayet|şikâyet|pişman|eksik|bozuk|kalitesiz|kırık|çalışmıyor|iade|dar geldi|küçük geldi|yırtıl'
VISIBILITY = r'(üstte|öne|ön planda|görünür|gözüksün|görünsün|yayınlansın).{0,45}(diye|için)|(?:diye|için).{0,30}(?:5|beş) yıldız'


def rule_signals(text):
    s = norm(text)
    neg = bool(re.search(NEGATIVE, s))
    explicit = bool(re.search(VISIBILITY, s)) and bool(re.search(r'(5|beş) (yıldız|puan)|yüksek (puan|yıldız)', s))
    result = {'negative_cue': neg, 'visibility': explicit}
    for name, pattern in TOPICS.items():
        # Only a co-occurring complaint cue; this does not establish aspect polarity.
        result[f'topic_{name}'] = bool(neg and re.search(pattern, s))
    return result


def review_signals(df, scores, threshold):
    out = pd.DataFrame([rule_signals(s) for s in df.comment], index=df.index).astype(float)
    out['negative_score'] = df.text_id.map(scores['negative_score'])
    out['positive_score'] = df.text_id.map(scores['positive_score'])
    nonempty = df.comment.str.strip().ne('')
    require(out.loc[nonempty, ['negative_score', 'positive_score']].notna().all().all(),
            'Incomplete sentiment cache; no automatic fallback or main-data subsampling.')
    out['negative_detected'] = (out.negative_score >= threshold).astype(float)
    out.loc[~nonempty, ['negative_detected', 'negative_score', 'positive_score']] = np.nan
    return out


def causal_suspicion(df):
    """Exact repetition, cross-product reuse and unusual five-star bursts.

    Counts use strictly earlier days. Same-day review order is unknown. No global
    future counts or masked-user identities. Common praise alone is insufficient.
    """
    result = pd.Series(0., index=df.index)
    history = Counter()
    products = {}
    daily = {}
    for date, group in df.sort_values('date', kind='stable').groupby('date', sort=True):
        for idx, row in group.iterrows():
            key = normalized_id(row.comment)
            long_enough = len(norm(row.comment).split()) >= 6
            repeat = min(history[key] / 5., 1.) if long_enough else 0.
            cross = float(long_enough and len(products.get(key, set()) - {row.product_id}) > 0)
            past = daily.get(row.product_id, [])
            recent = sum(n for d, n in past if date-pd.Timedelta(days=7) <= d < date)
            older = sum(n for d, n in past if date-pd.Timedelta(days=90) <= d < date-pd.Timedelta(days=7))
            expected = older / 83. * 7
            burst = float(row.point == 5 and recent >= 5 and recent > 3 * max(1., expected))
            # Burst alone gives only a modest review-priority signal.
            result.loc[idx] = (repeat + cross + burst) / 3
        for _, row in group.iterrows():
            if row.comment.strip():
                key = normalized_id(row.comment)
                history[key] += 1
                products.setdefault(key, set()).add(row.product_id)
        for product, g in group.groupby('product_id'):
            daily.setdefault(product, []).append((date, int(g.point.eq(5).sum())))
            daily[product] = [(d, n) for d, n in daily[product] if d >= date-pd.Timedelta(days=90)]
    return result


def add_near_repetition(df, cfg):
    """Bounded causal nearest-text signal: same product, preceding 30 days.

    Hashing avoids fitting a vocabulary on future data. At most the configured
    candidate count is considered; truncation is reported, never claimed exhaustive.
    """
    from sklearn.feature_extraction.text import HashingVectorizer
    vec = HashingVectorizer(analyzer='char', ngram_range=(3, 5), n_features=2**16,
                            alternate_sign=False, norm='l2')
    result = pd.Series(0., index=df.index)
    truncated = 0
    cap = cfg['overlap']['max_candidates']
    for _, group in df.groupby('product_id'):
        group = group.sort_values('date', kind='stable')
        unique = group.drop_duplicates('text_id')
        matrix = vec.transform(unique.comment.map(norm))
        positions = dict(zip(unique.text_id, range(len(unique))))
        dates = group.date.to_numpy()
        keys = group.text_id.to_numpy()
        for idx, row in group.iterrows():
            if len(norm(row.comment).split()) < 6:
                continue
            left = dates.searchsorted(np.datetime64(row.date-pd.Timedelta(days=30)), side='left')
            right = dates.searchsorted(np.datetime64(row.date), side='left')
            candidate_keys = list(dict.fromkeys(keys[left:right]))
            if len(candidate_keys) > cap:
                truncated += 1
                candidate_keys = candidate_keys[-cap:]
            if candidate_keys:
                q = matrix[positions[row.text_id]]
                x = matrix[[positions[key] for key in candidate_keys]]
                result.loc[idx] = float((x @ q.T).max())
    return result, truncated


class WindowFeatures:
    """Fit on training histories only; retain names to support grouped ablations."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.tfidf = TfidfVectorizer(preprocessor=norm, ngram_range=(1, 2),
                                     max_features=cfg['text_features'], min_df=2)
        self.svd = TruncatedSVD(n_components=cfg['svd_dim'], random_state=cfg['seeds'][0])
        self.scalers = {}
        self.names = {}
        self.embedding_cache = {}

    def fit(self, df, windows):
        ids = sorted(set(np.concatenate(windows.history_ids.to_list())))
        texts = df.loc[ids].drop_duplicates('text_id').comment
        texts = texts[texts.str.strip().ne('')]
        x = self.tfidf.fit_transform(texts)
        require(min(x.shape) > self.cfg['svd_dim'], 'Insufficient TF-IDF rank; approve dimension change.')
        self.svd.fit(x)
        return self

    def transform(self, df, windows, signals, fit=False):
        # Transform every unique text once per invocation; no dense TF-IDF matrix.
        needed_ids = np.unique(np.concatenate(windows.history_ids.to_list()))
        unique = df.loc[needed_ids].drop_duplicates('text_id')
        unseen = unique[~unique.text_id.isin(self.embedding_cache)]
        for begin in range(0, len(unseen), 4096):
            chunk = unseen.iloc[begin:begin+4096]
            embeddings = self.svd.transform(self.tfidf.transform(chunk.comment))
            self.embedding_cache.update(zip(chunk.text_id, embeddings))
        lookup = self.embedding_cache
        T, N, C, M = [], [], [], []
        for row in windows.itertuples():
            past = df.loc[row.history_ids]
            sig = signals.loc[row.history_ids]
            has_text = past.comment.str.strip().ne('')
            text_rows = past.loc[has_text]
            ts = sig.loc[has_text]
            mean = lambda col: float(ts[col].mean()) if len(ts) else 0.
            text = np.mean([lookup[k] for k in text_rows.text_id], axis=0) if len(text_rows) else np.zeros(self.cfg['svd_dim'])
            topic_names = [c for c in sig if c.startswith('topic_')]
            text_extra = [mean('negative_score'), mean('positive_score')] + [mean(c) for c in topic_names]
            numeric = [float(past.point.le(2).mean()), float(past.point.mean()), float(past.point.std(ddof=0)),
                       float(len(past)), float((row.t-past.date.max()).days)]
            numeric += [float(past.point.eq(k).mean()) for k in range(1, 6)]
            lows = []
            for offset in [90, 60, 30]:
                a, b = row.t-pd.Timedelta(days=offset), row.t-pd.Timedelta(days=offset-30)
                g = past[(past.date >= a) & (past.date < b)]
                rate = float(g.point.le(2).mean()) if len(g) else 0.
                numeric += [rate, float(len(g)), float(len(g) > 0)]
                lows.append(rate)
            numeric += [lows[-1]-lows[0]]
            high = past.point.ge(4) & has_text
            hdi = float(sig.loc[high, 'negative_detected'].mean()) if high.any() else 0.
            # Positive-score axis is not a calibrated star scale; retain both directions.
            rating = (past.loc[has_text, 'point'].to_numpy()-1)/4
            positive = ts.positive_score.to_numpy()
            dp = float(np.maximum(rating-positive, 0).mean()) if len(ts) else 0.
            dm = float(np.maximum(positive-rating, 0).mean()) if len(ts) else 0.
            hdi_early, hdi_late = [], []
            for dest, a, b in [(hdi_early, 90, 60), (hdi_late, 30, 0)]:
                mask = high & (past.date >= row.t-pd.Timedelta(days=a)) & (past.date < row.t-pd.Timedelta(days=b))
                dest.extend([float(sig.loc[mask, 'negative_detected'].mean()) if mask.any() else 0., float(mask.sum())])
            cross = [hdi, dp, dm, float(high.sum()), float(high.any()),
                     hdi_late[0]-hdi_early[0], hdi_early[1], hdi_late[1],
                     mean('visibility'), mean('suspicion'), mean('near_repeat')]
            T.append(np.r_[text, text_extra]); N.append(numeric); C.append(cross)
            M.append([float(has_text.any()), 1., float(has_text.mean())])
        arrays = dict(text=np.asarray(T), numeric=np.asarray(N), cross=np.asarray(C), mask=np.asarray(M))
        self.names['cross'] = ['hdi', 'discrepancy_high', 'discrepancy_low', 'high_n', 'hdi_observed',
                               'hdi_change', 'hdi_early_n', 'hdi_late_n', 'visibility', 'suspicion', 'near_repeat']
        self.names['numeric'] = ['past_low', 'mean', 'std', 'volume', 'recency'] + [f'star{k}' for k in range(1, 6)] + [f'bin{i}_{s}' for i in range(3) for s in ['low', 'volume', 'observed']] + ['low_change']
        for name in ['text', 'numeric', 'cross']:
            if fit:
                self.scalers[name] = StandardScaler().fit(arrays[name])
            arrays[name] = self.scalers[name].transform(arrays[name]).astype('float32')
        arrays['mask'] = arrays['mask'].astype('float32')
        return arrays
