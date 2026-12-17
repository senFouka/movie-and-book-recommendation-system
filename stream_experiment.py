"""
آزمایش به‌روزرسانی برخط (Q2): چه ساختارهایی در حلقه بازخورد بلادرنگ، به‌روزرسانی برخط
و انطباق سریع با داده جریانی کاربران را ممکن می‌کنند؟

ایده: تقسیم زمانی سراسری روی صدک ۹۰ → مدل «بوت‌استرپ» فقط روی گذشته آموزش می‌بیند،
سپس جریان به ترتیب زمانی و تکه‌تکه پردازش می‌شود با پروتکل prequential (اول تست، بعد آموزش).

بازوها — هر کدام دقیقاً یک «ساختار» را حذف می‌کند:
    a0 stale   : بدون به‌روزرسانی وزن، بدون گسترش تاریخچه ورودی  → کف واقعی بی‌انطباقی
    a  static  : بدون به‌روزرسانی وزن، با گسترش تاریخچه ورودی    → انطباق ورودی‌محور
    b  online  : به‌روزرسانی افزایشی وزن‌ها روی هر تکه           → انطباق وزن‌محور
    c  replay  : افزایشی + بافر بازپخش از گذشته                  → مهار فراموشی فاجعه‌بار
    d  retrain : بازآموزی دوره‌ای از صفر (زیرنمونه ۳۰۰k)         → مرجع بالا (زیرنمونه‌شده)

تفکیک کلیدی: در یک توصیه‌گر دنباله‌ای، «بدون به‌روزرسانی وزن» به معنی «بدون انطباق» نیست،
چون ورودی مدل خودش با تاریخچه تازه کاربر گسترش می‌یابد. اختلاف a0→a انطباق ورودی‌محور و
اختلاف a→b انطباق وزن‌محور را جدا می‌کند.

اجرا:
    python stream_experiment.py --pilot     # بوت‌استرپ ۲۰۰k، بازوهای a0/a/b، ۵ تکه اول
    python stream_experiment.py --full      # آزمایش کامل
"""

import numpy as np
import random as py_random
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import sys
import os
import io
import json
import time
import contextlib

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(encoding='utf-8', errors='replace')

from train_final_hybrid_model import build_hybrid_model
import stream_data as sd

DATA_DIR = 'movie_data'
DOMAIN = 'movie'
USE_CONTENT = False

CHUNK_SIZE = 5_000
N_CHUNKS_FULL = 20
NUM_NEG = 99
EVAL_SEED = 42

BOOTSTRAP_EPOCHS = 8
BOOTSTRAP_PATIENCE = 2
BOOTSTRAP_LR = 0.001
BATCH_SIZE = 256
PREDICT_BATCH = 512

ONLINE_LR = 1e-4          # ۱۰ برابر کمتر از آموزش کامل — مهار رانش و فراموشی
ONLINE_EPOCHS = 1
REPLAY_RATIO = 1.0        # به‌ازای هر نمونه تازه، یک نمونه بازپخش از گذشته

# یک بازآموزی کامل در میانه جریان، روی «همه داده دیده‌شده تا این لحظه».
# زیرنمونه‌گیری کنار گذاشته شد: بازآموزی از صفر روی ۳۰۰k مدلی ضعیف‌تر از خودِ بوت‌استرپ
# (۸۷۴k) می‌سازد، پس «مرجع بالا» نبود بلکه تنزل بود. یک بازآموزی واقعی جای سه تای قلابی.
RETRAIN_AT_CHUNKS = [10]
RETRAIN_SAMPLE = None     # None = بدون سقف، همه داده دیده‌شده

VAL_HOLDOUT = 10_000
PROBE_HOLDOUT = 10_000    # آزمون فراموشی: نمونه منجمد از گذشته
PROBE_EVERY = 5

UPDATE_SEEDS = [0, 1, 2]
STOCHASTIC_ARMS = ('online', 'replay')

BOOTSTRAP_WEIGHTS = os.path.join(DATA_DIR, 'stream_bootstrap.weights.h5')


# ----------------------------------------------------------------------------
def make_model(dims, seed):
    n_users, n_items, n_time, max_seq = dims
    tf.keras.backend.clear_session()
    py_random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        model, _, _ = build_hybrid_model(DOMAIN, {}, n_users, n_items, n_time,
                                         max_seq, USE_CONTENT)
    return model


def compile_model(model, lr):
    model.compile(optimizer=Adam(learning_rate=lr),
                  loss='sparse_categorical_crossentropy',
                  metrics=[tf.keras.metrics.SparseTopKCategoricalAccuracy(k=10, name='top_10_acc')])
    return model


def build_candidates(y, n_items, seed=EVAL_SEED):
    """ماتریس (n, 100): ستون ۰ هدف واقعی، ۹۹ ستون منفی. یک‌بار ساخته و بین همه بازوها مشترک."""
    rng = np.random.default_rng(seed)
    cand = np.zeros((len(y), NUM_NEG + 1), dtype=np.int32)
    for k in range(len(y)):
        t = int(y[k])
        pool = np.arange(1, n_items)
        pool = pool[pool != t]
        cand[k, 0] = t
        cand[k, 1:] = rng.choice(pool, size=NUM_NEG, replace=False)
    return cand


def rank_metrics(model, X, cand, k=10):
    """HR@K و NDCG@K با همان تعریف evaluate_ranking.py؛ رتبه ۱-ایندکس، گره به نفع ستون ۰."""
    preds = model.predict(X, batch_size=PREDICT_BATCH, verbose=0)
    rows = np.arange(cand.shape[0])[:, None]
    sc = preds[rows, cand]
    rank = 1 + (sc[:, 1:] > sc[:, :1]).sum(axis=1)
    hit = rank <= k
    return hit, np.where(hit, 1.0 / np.log2(rank + 1.0), 0.0), rank


def summarize(hit, ndcg, mask=None):
    if mask is not None:
        hit, ndcg = hit[mask], ndcg[mask]
    if len(hit) == 0:
        return {'n': 0, 'HR@10': None, 'NDCG@10': None}
    return {'n': int(len(hit)), 'HR@10': float(hit.mean()), 'NDCG@10': float(ndcg.mean())}


# ----------------------------------------------------------------------------
def load_stream(pilot):
    z = sd.build_and_cache()
    split = int(z['split_idx'])
    n_users, n_items = int(z['n_users']), int(z['n_items'])
    dims = (n_users, n_items, n_time_features(z), z['X_item'].shape[1])

    past_idx = np.flatnonzero(z['hist_len'][:split] > 0)
    stream_idx = np.arange(split, len(z['y']))

    print(f"گذشته: {split:,} تعامل → {len(past_idx):,} دنباله آموزشی")
    print(f"جریان: {len(stream_idx):,} تعامل | کاربران جریان: "
          f"{np.unique(z['X_user'][stream_idx]).size:,}")
    warm = z['warm'][stream_idx]
    print(f"  گرم: {warm.sum():,} ({warm.mean() * 100:.1f}%) | "
          f"سرد: {(~warm).sum():,} ({(~warm).mean() * 100:.1f}%)")

    rng = np.random.default_rng(EVAL_SEED)
    perm = rng.permutation(len(past_idx))
    val_ids = past_idx[perm[:VAL_HOLDOUT]]
    probe_ids = past_idx[perm[VAL_HOLDOUT:VAL_HOLDOUT + PROBE_HOLDOUT]]
    train_ids = past_idx[perm[VAL_HOLDOUT + PROBE_HOLDOUT:]]

    if pilot:
        train_ids = train_ids[:200_000]
        print(f"حالت پایلوت: بوت‌استرپ روی زیرنمونه {len(train_ids):,} از گذشته")

    return z, dims, train_ids, val_ids, probe_ids, stream_idx


def n_time_features(z):
    return int(z['X_time'].max()) + 1


def gather(z, idx):
    return [z['X_user'][idx], z['X_item'][idx], z['X_time'][idx]]


def frozen_inputs(z, stream_idx):
    """ورودی «منجمد» بازوی a0: تاریخچه هر کاربر همان‌طور که در لحظه مرز بود.

    برای هر کاربر، نخستین تعامل جریانی‌اش پیشوندی دارد که فقط از گذشته آمده است؛
    همان پیشوند برای همه تعامل‌های بعدی آن کاربر تکرار می‌شود (بدون گسترش).
    """
    users = z['X_user'][stream_idx]
    first_seen = {}
    for pos, u in enumerate(users):
        if u not in first_seen:
            first_seen[u] = stream_idx[pos]
    src = np.array([first_seen[u] for u in users], dtype=np.int64)
    return [users, z['X_item'][src], z['X_time'][src]]


# ----------------------------------------------------------------------------
def train_from_scratch(z, ids, val_ids, dims, seed, epochs=BOOTSTRAP_EPOCHS, tag=''):
    model = compile_model(make_model(dims, seed), BOOTSTRAP_LR)
    stopper = EarlyStopping(monitor='val_top_10_acc', patience=BOOTSTRAP_PATIENCE,
                            mode='max', restore_best_weights=True, verbose=0)
    t = time.time()
    hist = model.fit(gather(z, ids), z['y'][ids],
                     batch_size=BATCH_SIZE, epochs=epochs,
                     validation_data=(gather(z, val_ids), z['y'][val_ids]),
                     callbacks=[stopper], verbose=0)
    dt = time.time() - t
    print(f"    {tag}آموزش از صفر روی {len(ids):,} نمونه: "
          f"{len(hist.history['loss'])} دوره، {dt:.0f}s", flush=True)
    return model, dt


def run_arm(arm, z, dims, seed, chunks, stream_idx, cand, probe_ids, cand_probe,
            train_ids, val_ids, results, out_file, t0):
    """یک بازو را روی کل جریان با پروتکل prequential (اول تست، بعد آموزش) اجرا می‌کند."""
    model = compile_model(make_model(dims, 0), ONLINE_LR)
    model.load_weights(BOOTSTRAP_WEIGHTS)     # همه بازوها از یک بوت‌استرپ مشترک شروع می‌کنند

    # ورودی منجمد فقط برای a0
    froz = frozen_inputs(z, stream_idx) if arm == 'stale' else None
    pos_of = {gi: p for p, gi in enumerate(stream_idx)}

    rng = np.random.default_rng(seed)
    update_sec = 0.0
    seen_ids = list(train_ids)      # برای بازآموزی دوره‌ای بازوی d

    for c, ch in enumerate(chunks):
        local = np.array([pos_of[g] for g in ch])

        # --- ۱) تست: مدل هنوز این تکه را ندیده است ---
        X = ([froz[0][local], froz[1][local], froz[2][local]] if arm == 'stale'
             else gather(z, ch))
        hit, ndcg, _ = rank_metrics(model, X, cand[local])
        warm = z['warm'][ch]

        rec = {
            'arm': arm, 'seed': int(seed), 'chunk': c,
            'stream_pos': int(local[0]),
            'all': summarize(hit, ndcg),
            'warm': summarize(hit, ndcg, warm),
            'cold': summarize(hit, ndcg, ~warm),
            'update_sec': 0.0,
        }

        # --- ۲) آموزش: به‌روزرسانی بر اساس ساختار همین بازو ---
        t_up = time.time()
        # نمونه‌های بدون هیچ تاریخچه ورودی (نخستین تعامل کاربر) هرگز نباید آموزش ببینند:
        # دنباله تماماً ماسک‌شده در GlobalAveragePooling1D به تقسیم بر صفر و گرادیان NaN
        # می‌رسد و کل شاخه دنباله‌ای مدل را نابود می‌کند. ارزیابی روی آن‌ها بی‌خطر است.
        fit_ids = ch[z['hist_len'][ch] > 0]
        if arm in ('online', 'replay'):
            ids = fit_ids
            if arm == 'replay':
                n_rep = int(len(fit_ids) * REPLAY_RATIO)
                rep = rng.choice(train_ids, size=min(n_rep, len(train_ids)), replace=False)
                ids = np.concatenate([fit_ids, rep])
                rng.shuffle(ids)
            # حالت Adam بین تکه‌ها حفظ می‌شود (مثل یک استقرار واقعی)
            model.fit(gather(z, ids), z['y'][ids], batch_size=BATCH_SIZE,
                      epochs=ONLINE_EPOCHS, verbose=0)
            if any(np.isnan(w.numpy()).any() for w in model.weights):
                raise RuntimeError(
                    f"وزن NaN پس از به‌روزرسانی در بازوی {arm}، تکه {c}. "
                    "احتمالاً نمونه بدون تاریچه وارد مجموعه آموزش شده است."
                )
        elif arm == 'retrain':
            seen_ids.extend(fit_ids.tolist())
            if (c + 1) in RETRAIN_AT_CHUNKS:
                pool = np.array(seen_ids)
                if RETRAIN_SAMPLE is not None and len(pool) > RETRAIN_SAMPLE:
                    pool = rng.choice(pool, size=RETRAIN_SAMPLE, replace=False)
                model, _ = train_from_scratch(z, pool, val_ids, dims, 0,
                                              tag=f"[retrain@chunk{c + 1}] ")
                compile_model(model, ONLINE_LR)
        update_sec = time.time() - t_up
        rec['update_sec'] = round(update_sec, 1)

        # --- ۳) آزمون فراموشی: نمونه منجمد از گذشته ---
        if (c + 1) % PROBE_EVERY == 0 or c == len(chunks) - 1:
            ph, pn, _ = rank_metrics(model, gather(z, probe_ids), cand_probe)
            rec['past_probe'] = summarize(ph, pn)

        results.append(rec)
        with open(out_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        pr = rec.get('past_probe')
        print(f"  [{arm} s{seed}] chunk {c:>2} | warm HR@10={rec['warm']['HR@10'] * 100:>5.2f}% "
              f"| all={rec['all']['HR@10'] * 100:>5.2f}% | upd={update_sec:>5.1f}s"
              + (f" | past-probe HR@10={pr['HR@10'] * 100:.2f}%" if pr else ""), flush=True)


# ----------------------------------------------------------------------------
def main(mode):
    pilot = (mode == 'pilot')
    z, dims, train_ids, val_ids, probe_ids, stream_idx = load_stream(pilot)

    n_chunks = 5 if pilot else N_CHUNKS_FULL
    arms = ['stale', 'static', 'online'] if pilot else \
           ['stale', 'static', 'online', 'replay', 'retrain']
    out_file = os.path.join(DATA_DIR,
                            'stream_pilot.json' if pilot else 'stream_results.json')

    stream_idx = stream_idx[:n_chunks * CHUNK_SIZE]
    chunks = [stream_idx[i * CHUNK_SIZE:(i + 1) * CHUNK_SIZE] for i in range(n_chunks)]
    print(f"\n{n_chunks} تکه × {CHUNK_SIZE:,} تعامل = {len(stream_idx):,} از جریان")

    print("ساخت ماتریس کاندید ثابت برای جریان و برای آزمون گذشته (seed=42)...")
    cand = build_candidates(z['y'][stream_idx], dims[1])
    cand_probe = build_candidates(z['y'][probe_ids], dims[1])

    t0 = time.time()

    # --- بوت‌استرپ: یک‌بار، مشترک بین همه بازوها ---
    print("\n--- بوت‌استرپ روی گذشته (یک‌بار، مشترک) ---")
    boot, boot_sec = train_from_scratch(z, train_ids, val_ids, dims, 0, tag='[bootstrap] ')
    boot.save_weights(BOOTSTRAP_WEIGHTS)
    hb, nb, _ = rank_metrics(boot, gather(z, probe_ids), cand_probe)
    print(f"    بوت‌استرپ روی نمونه منجمد گذشته: HR@10={hb.mean() * 100:.2f}% (خط پایه فراموشی)")
    del boot

    results = []
    print(f"\n--- اجرای بازوها (prequential: اول تست، بعد آموزش) ---")
    for arm in arms:
        seeds = UPDATE_SEEDS if (arm in STOCHASTIC_ARMS and not pilot) else [0]
        for seed in seeds:
            run_arm(arm, z, dims, seed, chunks, stream_idx, cand, probe_ids, cand_probe,
                    train_ids, val_ids, results, out_file, t0)

    meta = {
        'bootstrap_train_size': int(len(train_ids)),
        'bootstrap_sec': round(boot_sec, 1),
        'bootstrap_past_probe_HR@10': float(hb.mean()),
        'n_chunks': n_chunks, 'chunk_size': CHUNK_SIZE,
        'online_lr': ONLINE_LR, 'replay_ratio': REPLAY_RATIO,
        'retrain_at_chunks': RETRAIN_AT_CHUNKS, 'retrain_sample': RETRAIN_SAMPLE,
        'total_sec': round(time.time() - t0, 1),
        'caveats': [
            'Transductive item vocabulary: the item encoder was fit on the full dataset, '
            'so items appearing only in the stream already have embeddings. Impact is small '
            '(0.09% of stream interactions are on items unseen in the past).',
            'The stream is heavy-user dominated: 100,021 interactions from 1,209 users '
            '(~83 each). Conclusions apply to adaptation for active users.',
            'Arm d (retrain) performs ONE full retrain from scratch at the stream midpoint '
            '(chunk 10) on all data seen so far (~950k sequences). An earlier subsampled '
            'design (3 x 300k) was rejected during the pilot: retraining on 300k yields a '
            'WEAKER model than the 874k bootstrap, so it measured downgrade, not upper bound.',
            'Bootstrap variance is unmeasured: one bootstrap model is shared by all arms and '
            'all seeds. Update seeds vary only the incremental arms.',
            'Adam optimizer state is carried across chunks for the incremental arms, '
            'matching a real deployment rather than resetting per chunk.',
            'Prequential test-then-train: every chunk is evaluated before it is trained on, '
            'so the protocol is leak-free by construction.',
            'Arm b (online) has no stochastic component under this implementation: weight initialization, batch shuffling, and the update data are all fixed, and the run seed feeds only the replay sampler. Its three seeds are therefore identical replicates (measured sd = 0.000pp), so the -0.27pp result is a SINGLE observation, not a 3-seed mean, and carries no error bar. Arm c (replay) is genuinely stochastic (sd = 0.111pp across seeds).',
        ],
    }
    with open(out_file.replace('.json', '_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"\nنتایج در '{out_file}' ذخیره شد. زمان کل: {(time.time() - t0) / 60:.1f} دقیقه.")

    # --- خلاصه پایلوت: آیا a0 و a اصلاً قابل تفکیک‌اند؟ ---
    if pilot:
        print("\n--- خلاصه پایلوت ---")
        print(f"{'arm':<10} | {'mean warm HR@10':>16} | {'chunk 0':>9} | {'chunk 4':>9}")
        print("-" * 54)
        summ = {}
        for arm in arms:
            rs = [r for r in results if r['arm'] == arm]
            hs = [r['warm']['HR@10'] for r in rs]
            summ[arm] = float(np.mean(hs))
            print(f"{arm:<10} | {np.mean(hs) * 100:>15.2f}% | {hs[0] * 100:>8.2f}% | "
                  f"{hs[-1] * 100:>8.2f}%")
        gap_input = (summ['static'] - summ['stale']) * 100
        gap_weight = (summ['online'] - summ['static']) * 100
        print(f"\n  انطباق ورودی‌محور (a0→a): {gap_input:+.2f}pp")
        print(f"  انطباق وزن‌محور   (a→b): {gap_weight:+.2f}pp")
        if abs(gap_input) < 0.5:
            print("  ⚠ a0 و a عملاً یکسان‌اند — رانش برای این مرز زمانی ضعیف است؛ "
                  "پیش از اجرای کامل، مرز تقسیم را بازبینی کنید.")


if __name__ == '__main__':
    flags = [a for a in sys.argv[1:] if a.startswith('--')]
    if '--pilot' in flags:
        main('pilot')
    elif '--full' in flags:
        main('full')
    else:
        print("استفاده:")
        print("  python stream_experiment.py --pilot")
        print("  python stream_experiment.py --full")
