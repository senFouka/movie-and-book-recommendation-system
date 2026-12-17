"""
بازسازی داده‌های جریانی (stream) از ratings.dat با همان انکودرهای ذخیره‌شده.

چرا بازسازی لازم است: processed_data.npz فقط TimeOfDay را نگه می‌دارد و «مُهر زمانی
مطلق» را دور می‌ریزد، در حالی که شبیه‌سازی جریان به ترتیب زمانی سراسری نیاز دارد.

خروجی (کش‌شده در movie_data/stream_data.npz):
    همه تعامل‌ها به ترتیب زمانی سراسری، به شکل دنباله‌های آماده مدل:
        X_user[i], X_item[i] (۲۰ آیتم قبلی), X_time[i] (۲۰ زمان قبلی), y[i] (آیتم فعلی)
    به‌همراه split_idx: مرز «گذشته | جریان» روی صدک ۹۰ زمان.

اعتبارسنجی هم‌ترازی: مجموعه تست leave-two-out با همین مسیر بازسازی و با مدل ذخیره‌شده
ارزیابی می‌شود؛ اگر HR@10 با ranking_metrics.json یکی درنیامد، بازسازی غلط است.
"""

import numpy as np
import pandas as pd
import joblib
import os
import sys

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(encoding='utf-8', errors='replace')

DATA_DIR = 'movie_data'
CACHE = os.path.join(DATA_DIR, 'stream_data.npz')
MAX_SEQ = 20
SPLIT_QUANTILE = 0.9


def get_time_of_day(hour):
    """عیناً همان تابع build_dataset.py — هر انحرافی یعنی ناهم‌ترازی ویژگی زمان."""
    if 5 <= hour < 12: return 'Morning'
    elif 12 <= hour < 17: return 'Afternoon'
    elif 17 <= hour < 21: return 'Evening'
    else: return 'Night'


def load_encoded_frame():
    """ratings.dat را با انکودرهای ذخیره‌شده کدگذاری می‌کند (بدون fit مجدد)."""
    d = pd.read_csv(os.path.join(DATA_DIR, 'ratings.dat'), sep='::',
                    names=['UserID', 'ItemID', 'Rating', 'Timestamp'],
                    engine='python', encoding='latin-1')

    user_encoder = joblib.load(os.path.join(DATA_DIR, 'user_encoder.joblib'))
    item_encoder = joblib.load(os.path.join(DATA_DIR, 'item_encoder.joblib'))
    time_encoder = joblib.load(os.path.join(DATA_DIR, 'time_encoder.joblib'))

    d['DateTime'] = pd.to_datetime(d['Timestamp'], unit='s')
    d['TimeOfDay'] = d['DateTime'].dt.hour.apply(get_time_of_day)

    # transform (نه fit_transform): اندیس‌ها باید دقیقاً با مدل آموزش‌دیده یکی باشند
    d['u'] = user_encoder.transform(d['UserID'])
    d['i'] = item_encoder.transform(d['ItemID']) + 1
    d['t'] = time_encoder.transform(d['TimeOfDay']) + 1
    return d, len(user_encoder.classes_), len(item_encoder.classes_) + 1


def build_global_sequences(d):
    """همه تعامل‌ها را به ترتیب زمانی سراسری به دنباله (پیشوند → آیتم فعلی) تبدیل می‌کند.

    پیشوند هر نمونه فقط شامل آیتم‌هایی است که «اکیداً پیش‌تر» در ترتیب سراسری آمده‌اند،
    پس نشت زمانی ممکن نیست. گره‌های هم‌زمان با ترتیب پایدار (Timestamp, u, i) باز می‌شوند.
    """
    d = d.sort_values(['Timestamp', 'u', 'i'], kind='mergesort').reset_index(drop=True)

    n = len(d)
    users = d['u'].to_numpy(np.int32)
    items = d['i'].to_numpy(np.int32)
    times = d['t'].to_numpy(np.int32)
    ts = d['Timestamp'].to_numpy(np.int64)

    X_item = np.zeros((n, MAX_SEQ), dtype=np.int32)
    X_time = np.zeros((n, MAX_SEQ), dtype=np.int32)
    hist_len = np.zeros(n, dtype=np.int32)

    n_users = int(users.max()) + 1
    hist_i = [[] for _ in range(n_users)]
    hist_t = [[] for _ in range(n_users)]

    for k in range(n):
        u = users[k]
        hi, ht = hist_i[u], hist_t[u]
        L = len(hi)
        hist_len[k] = L
        if L:
            take = min(L, MAX_SEQ)
            # padding='pre' — دقیقاً مثل build_dataset.py
            X_item[k, MAX_SEQ - take:] = hi[-take:]
            X_time[k, MAX_SEQ - take:] = ht[-take:]
        hi.append(items[k])
        ht.append(times[k])

    return {
        'X_user': users, 'X_item': X_item, 'X_time': X_time,
        'y': items, 'timestamp': ts, 'hist_len': hist_len,
    }


def build_and_cache(force=False):
    if os.path.exists(CACHE) and not force:
        z = np.load(CACHE)
        return {k: z[k] for k in z.files}

    print("--- بازسازی داده جریانی از ratings.dat ---")
    d, n_users, n_items = load_encoded_frame()
    print(f"تعامل‌ها: {len(d):,} | کاربران: {n_users:,} | آیتم‌ها (با پدینگ): {n_items:,}")

    seq = build_global_sequences(d)

    T = np.quantile(seq['timestamp'], SPLIT_QUANTILE)
    split_idx = int(np.searchsorted(seq['timestamp'], T, side='right'))
    print(f"مرز گذشته/جریان روی صدک {SPLIT_QUANTILE}: "
          f"گذشته={split_idx:,} | جریان={len(seq['y']) - split_idx:,}")

    # کاربر «گرم» = پیش از مرز حداقل یک تعامل داشته است
    past_users = np.unique(seq['X_user'][:split_idx])
    warm_mask = np.isin(seq['X_user'], past_users)

    payload = dict(seq)
    payload['split_idx'] = np.int64(split_idx)
    payload['n_users'] = np.int64(n_users)
    payload['n_items'] = np.int64(n_items)
    payload['warm'] = warm_mask
    np.savez_compressed(CACHE, **payload)
    print(f"کش در '{CACHE}' ذخیره شد.")
    return payload


if __name__ == '__main__':
    build_and_cache(force='--force' in sys.argv)
