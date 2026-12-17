"""
آزمایش یادگیری فعال (Active Learning) روی مدل هیبرید موجود.

پرسش پژوهشی:
    کدام راهبردهای انتخاب نمونه بیشترین اطلاعات آموزشی را با کمترین دخالت کاربر فراهم می‌کنند؟

قاب‌بندی دقیق (این جمله باید عیناً در گزارش بیاید):
    این آزمایش «انتخاب هدفِ نظارتی تحت بودجه برچسب‌زنی» است، نه یادگیری فعالِ کلاسیک با
    برچسب کاملاً ناشناخته. واحد اکتساب یک نمونه آموزشی (کاربر، پیشوند تاریخچه → آیتم بعدی)
    است و تاریخچه‌ها از پیش مشاهده‌شده‌اند؛ آنچه اکتساب می‌شود فقط «هدف نظارتی» است.
    در نتیجه برچسب نمونه i بخشی از ورودی نمونه i+1 همان کاربر است و مخزن i.i.d. نیست.
    اکتساب در سطح «کاربر» (که این نشت را ندارد) به‌عنوان کار آینده مطرح است.

پروتکل:
    - دامنه: movie (مدل پایه، بدون شاخه محتوا)
    - معماری: دقیقاً build_hybrid_model از train_final_hybrid_model.py (بدون هیچ تغییری)
    - ارزیابی: همان پروتکل ۱ مثبت در برابر ۹۹ منفی، HR@10 / NDCG@10
    - ماتریس ۱۰۰ کاندید یک‌بار با seed=42 ساخته و در تمام دورها/راهبردها/seedها ثابت می‌ماند
    - در هر دور مدل «از صفر» بازآموزی می‌شود (نه warm-start)

اجرا:
    python active_learning_experiment.py --pilot        # فقط Random در کوچک‌ترین و بزرگ‌ترین بودجه
    python active_learning_experiment.py --full         # ماتریس کامل ۳ راهبرد × ۳ seed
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

# روی ویندوز اگر خروجی به فایل/pipe هدایت شود، پایتون از cp1252 استفاده می‌کند.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(encoding='utf-8', errors='replace')

from train_final_hybrid_model import build_hybrid_model

# ----------------------------------------------------------------------------
# پارامترهای آزمایش
# ----------------------------------------------------------------------------
DOMAIN = 'movie'
USE_CONTENT = False          # مدل پایه؛ شاخه محتوا خارج از دامنه این آزمایش است

BUDGETS = [2000, 5000, 10000, 20000, 40000, 80000]   # اندازه تجمعی مجموعه برچسب‌خورده
SEED_SIZE = BUDGETS[0]

# پنجره کاندید در هر دور. باید «به‌قدر کافی بزرگ‌تر از تعداد انتخابی» باشد وگرنه راهبرد
# عملاً حق انتخاب ندارد و به Random تباه می‌شود (اگر window == n_select، همه‌چیز انتخاب می‌شود).
CANDIDATE_SELECTIVITY = 4    # پنجره ≈ ۴ برابر تعداد انتخابی
CANDIDATE_POOL_MIN = 30_000
CANDIDATE_POOL_MAX = 200_000
SCORE_CHUNK = 8_192          # امتیازدهی تکه‌تکه: ماتریس (chunk × n_items) هرگز کامل ساخته نمی‌شود

MAX_EPOCHS = 8
PATIENCE = 2
BATCH_SIZE = 256
PREDICT_BATCH = 512
LEARNING_RATE = 0.001

NUM_NEG = 99                 # همان پروتکل ارزیابی موجود
EVAL_SEED = 42               # seed ساخت ماتریس کاندیدها (ثابت و مشترک)
RUN_SEEDS = [0, 1, 2]        # seedهای تکرار برای ماتریس کامل
STRATEGIES = ['random', 'entropy', 'margin']

CEILING_HR10 = 0.7814569536423841    # مدل کامل — movie_data/ranking_metrics.json
WALL_CLOCK_GUARD_SEC = int(os.environ.get('AL_WALL_CLOCK_MIN', 55)) * 60
# محافظ زمانی نشست Kaggle؛ با AL_WALL_CLOCK_MIN قابل تنظیم است (اجرای محلی طولانی‌تر)


# ----------------------------------------------------------------------------
# ارزیابی: ماتریس کاندید ثابت + HR@10 / NDCG@10
# ----------------------------------------------------------------------------
def build_candidate_matrix(y_test, n_items, seed=EVAL_SEED):
    """ماتریس (n_test, 100): ستون ۰ آیتم مثبت، ۹۹ ستون بعدی منفی‌های نمونه‌برداری‌شده.

    یک‌بار ساخته می‌شود و در همه دورها/راهبردها/seedها عیناً به کار می‌رود؛ در غیر این
    صورت نوفه نمونه‌برداری منفی‌ها با اختلاف واقعی راهبردها هم‌مرتبه می‌شود.
    """
    rng = np.random.default_rng(seed)
    n_test = len(y_test)
    cand = np.zeros((n_test, NUM_NEG + 1), dtype=np.int32)
    for i in range(n_test):
        target = int(y_test[i])
        pool = np.arange(1, n_items)
        pool = pool[pool != target]
        cand[i, 0] = target
        cand[i, 1:] = rng.choice(pool, size=NUM_NEG, replace=False)
    return cand


def evaluate_hr_ndcg(model, X_test, cand, k=10):
    """HR@K و NDCG@K روی پروتکل ۱-در-برابر-۹۹، با همان تعریف evaluate_ranking.py."""
    preds = model.predict(X_test, batch_size=PREDICT_BATCH, verbose=0)
    rows = np.arange(cand.shape[0])[:, None]
    scores = preds[rows, cand]                      # (n_test, 100)

    # رتبه ۱-ایندکس آیتم مثبت (ستون ۰). گره‌ها به نفع ستون ۰ باز می‌شوند، دقیقاً مانند
    # argsort(-scores, kind='stable') که به اندیس کمتر اولویت می‌دهد.
    rank = 1 + (scores[:, 1:] > scores[:, :1]).sum(axis=1)
    hit = rank <= k
    hr = float(hit.mean())
    ndcg = float(np.where(hit, 1.0 / np.log2(rank + 1.0), 0.0).mean())
    return hr, ndcg, float(rank.mean())


# ----------------------------------------------------------------------------
# راهبردهای انتخاب نمونه
# ----------------------------------------------------------------------------
def _chunk_scores(strategy, probs):
    """امتیاز اکتساب برای یک تکه از خروجی softmax. بیشترین امتیاز = بیشترین اولویت."""
    if strategy == 'entropy':
        p = np.clip(probs, 1e-12, 1.0)
        return -(p * np.log(p)).sum(axis=1)
    if strategy == 'margin':
        # کمترین فاصله دو کلاس برتر = مبهم‌ترین؛ منفی می‌کنیم تا «بیشترین» انتخاب شود
        part = np.partition(probs, -2, axis=1)
        return -(part[:, -1] - part[:, -2])
    raise ValueError(f"راهبرد امتیازدهی ناشناخته: {strategy}")


def score_window(strategy, model, X_train, window):
    """امتیاز اکتساب برای همه نمونه‌های پنجره، به‌صورت تکه‌تکه.

    ماتریس کامل (len(window) × n_items) هرگز ساخته نمی‌شود: برای پنجره ۲۰۰ هزارتایی و
    ۳۷۰۷ آیتم، آن ماتریس حدود ۳ گیگابایت رم می‌خواست.
    """
    out = np.empty(len(window), dtype=np.float32)
    for s in range(0, len(window), SCORE_CHUNK):
        e = min(s + SCORE_CHUNK, len(window))
        sl = window[s:e]
        probs = model.predict([x[sl] for x in X_train],
                              batch_size=PREDICT_BATCH, verbose=0)
        out[s:e] = _chunk_scores(strategy, probs)
    return out


def select_from_window(strategy, model, X_train, window, n_select, rng,
                       hybrid_factor=2):
    """اندیس‌های (سراسری) نمونه‌های انتخابی از میان پنجره کاندید."""
    if strategy == 'random':
        return rng.choice(window, size=n_select, replace=False)

    if strategy == 'entropy_random':
        # راهبرد پشتیبان (فقط اگر پایلوت/ماتریس نشان دهد entropy بازنده است):
        # ۲b نمونه پرآنتروپی را بگیر و از میانشان b تا تصادفی بردار.
        scores = score_window('entropy', model, X_train, window)
        wide = min(hybrid_factor * n_select, len(scores))
        top = np.argpartition(-scores, wide - 1)[:wide]
        return window[rng.choice(top, size=n_select, replace=False)]

    scores = score_window(strategy, model, X_train, window)
    return window[np.argpartition(-scores, n_select - 1)[:n_select]]


def candidate_window(unlabeled, n_select, rng):
    """پنجره تصادفی کاندید؛ همیشه به‌قدر کافی بزرگ‌تر از n_select تا انتخاب معنا داشته باشد."""
    size = max(CANDIDATE_POOL_MIN, CANDIDATE_SELECTIVITY * n_select)
    size = min(size, CANDIDATE_POOL_MAX, len(unlabeled))
    if size < n_select:
        raise RuntimeError(
            f"پنجره کاندید ({size:,}) کوچک‌تر از تعداد انتخابی ({n_select:,}) است."
        )
    return rng.choice(unlabeled, size=size, replace=False)


# ----------------------------------------------------------------------------
# آموزش یک دور (از صفر)
# ----------------------------------------------------------------------------
def train_on_subset(idx, X_train, y_train, X_val, y_val, data, dims, init_seed):
    """مدل را از صفر روی زیرمجموعه idx آموزش می‌دهد."""
    n_users, n_items, n_time_features, max_seq = dims

    # ترتیب مهم است: اول پاک‌سازی نشست، بعد تثبیت seed تا مقداردهی اولیه وزن‌ها
    # برای یک run_seed مشخص در همه راهبردها یکسان باشد.
    tf.keras.backend.clear_session()
    py_random.seed(init_seed)
    np.random.seed(init_seed)
    tf.random.set_seed(init_seed)

    # build_hybrid_model خلاصه مدل را چاپ می‌کند؛ در ۵۴ بار ساخت فقط نویز است.
    with contextlib.redirect_stdout(io.StringIO()):
        model, _, _ = build_hybrid_model(
            DOMAIN, data, n_users, n_items, n_time_features, max_seq, USE_CONTENT
        )

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='sparse_categorical_crossentropy',
        metrics=[tf.keras.metrics.SparseTopKCategoricalAccuracy(k=10, name='top_10_acc')],
    )
    stopper = EarlyStopping(monitor='val_top_10_acc', patience=PATIENCE,
                            mode='max', restore_best_weights=True, verbose=0)

    hist = model.fit(
        [x[idx] for x in X_train], y_train[idx],
        batch_size=BATCH_SIZE, epochs=MAX_EPOCHS,
        validation_data=(X_val, y_val),
        callbacks=[stopper], verbose=0,
    )
    return model, len(hist.history['loss'])


# ----------------------------------------------------------------------------
# یک اجرای کامل یادگیری فعال برای یک (راهبرد، seed)
# ----------------------------------------------------------------------------
def run_active_learning(strategy, run_seed, budgets, ctx, results, out_file, t0):
    X_train, y_train, X_val, y_val, X_test, cand, data, dims = ctx
    pool_size = len(y_train)
    rng = np.random.default_rng(run_seed)

    # --- بذر اولیه: تصادفی و دقیقاً یکسان برای همه راهبردها با همین run_seed ---
    labeled = np.random.default_rng(run_seed).choice(
        pool_size, size=budgets[0], replace=False
    )
    labeled_mask = np.zeros(pool_size, dtype=bool)
    labeled_mask[labeled] = True
    model = None

    for r, budget in enumerate(budgets):
        score_sec = 0.0
        if budget > len(labeled):
            assert model is not None, "اکتساب پیش از آموزش دور اول ممکن نیست"
            n_select = budget - len(labeled)
            unlabeled = np.flatnonzero(~labeled_mask)
            window = candidate_window(unlabeled, n_select, rng)

            t_score = time.time()
            newly = select_from_window(strategy, model, X_train, window, n_select, rng)
            score_sec = time.time() - t_score

            labeled = np.concatenate([labeled, newly])
            labeled_mask[newly] = True

        # --- بازآموزی از صفر روی مجموعه برچسب‌خوردهٔ فعلی ---
        t_train = time.time()
        model, epochs_run = train_on_subset(
            labeled, X_train, y_train, X_val, y_val, data, dims, init_seed=run_seed
        )
        train_sec = time.time() - t_train

        t_eval = time.time()
        hr, ndcg, mean_rank = evaluate_hr_ndcg(model, X_test, cand)
        eval_sec = time.time() - t_eval

        rec = {
            'strategy': strategy,
            'run_seed': int(run_seed),
            'round': r,
            'n_labeled': int(len(labeled)),
            'pct_of_pool': round(100.0 * len(labeled) / pool_size, 3),
            'distinct_users': int(np.unique(X_train[0][labeled]).size),
            'HR@10': hr,
            'NDCG@10': ndcg,
            'mean_rank': mean_rank,
            'pct_of_ceiling': round(100.0 * hr / CEILING_HR10, 2),
            'epochs_run': int(epochs_run),
            'train_sec': round(train_sec, 1),
            'score_sec': round(score_sec, 1),
            'eval_sec': round(eval_sec, 1),
            'elapsed_total_sec': round(time.time() - t0, 1),
        }
        results.append(rec)
        with open(out_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"  [{strategy} s{run_seed}] n={rec['n_labeled']:>6,} "
              f"({rec['pct_of_pool']:>5.2f}%) | users={rec['distinct_users']:>5,} | "
              f"HR@10={hr * 100:>5.2f}% ({rec['pct_of_ceiling']:>5.1f}% سقف) | "
              f"NDCG@10={ndcg * 100:>5.2f}% | ep={epochs_run} | "
              f"train={train_sec:>6.1f}s score={score_sec:>5.1f}s eval={eval_sec:>4.1f}s "
              f"| total={rec['elapsed_total_sec'] / 60:.1f}m", flush=True)

        if time.time() - t0 > WALL_CLOCK_GUARD_SEC:
            print("  ⚠ محافظ زمانی فعال شد؛ اجرا نیمه‌کاره متوقف می‌شود.")
            return False
    return True


# ----------------------------------------------------------------------------
def load_context():
    data_dir = f"{DOMAIN}_data"
    processed = os.path.join(data_dir, 'processed_data.npz')
    if not os.path.exists(processed):
        print(f"فایل '{processed}' پیدا نشد. ابتدا build_dataset.py را اجرا کنید.")
        sys.exit(1)

    data = np.load(processed)
    X_train = [data['X_user_train'], data['X_item_train'], data['X_time_train']]
    y_train = data['y_train']
    X_val = [data['X_user_val'], data['X_item_val'], data['X_time_val']]
    y_val = data['y_val']
    X_test = [data['X_user_test'], data['X_item_test'], data['X_time_test']]
    y_test = data['y_test']

    n_users = int(data['n_users'])
    n_items = int(data['n_items'])
    n_time_features = int(data['n_time_features'])
    max_seq = data['X_item_train'].shape[1]
    dims = (n_users, n_items, n_time_features, max_seq)

    print(f"مخزن آموزشی: {len(y_train):,} نمونه | کاربران: {n_users:,} | آیتم‌ها: {n_items:,}")
    print(f"val: {len(y_val):,} | test: {len(y_test):,}")
    print(f"GPU: {tf.config.list_physical_devices('GPU') or 'ندارد (CPU)'}")

    print(f"ساخت ماتریس ثابت {len(y_test)}×{NUM_NEG + 1} کاندید (seed={EVAL_SEED})...")
    cand = build_candidate_matrix(y_test, n_items)

    return (X_train, y_train, X_val, y_val, X_test, cand, data, dims)


def main(mode):
    data_dir = f"{DOMAIN}_data"
    ctx = load_context()
    t0 = time.time()

    if mode == 'pilot':
        budgets = [BUDGETS[0], BUDGETS[-1]]
        strategies, seeds = ['random'], [RUN_SEEDS[0]]
        out_file = os.path.join(data_dir, 'active_learning_pilot.json')
        print(f"\n=== پایلوت: Random در بودجه‌های {budgets} ===")
        print("هدف: اعتبارسنجی پنجره بودجه و زمان واقعی هر دور، پیش از ماتریس کامل.\n")
    elif mode == 'hybrid':
        # راهبرد پشتیبان: فقط وقتی اجرا می‌شود که entropy/margin به Random ببازند.
        # نتایج به همان فایل «افزوده» می‌شود تا تحلیل هر چهار راهبرد را یک‌جا ببیند.
        budgets = BUDGETS
        strategies, seeds = ['entropy_random'], RUN_SEEDS
        out_file = os.path.join(data_dir, 'active_learning_results.json')
        print(f"\n=== fallback strategy: entropy_random x seeds {seeds} ===\n")
    else:
        budgets = BUDGETS
        strategies, seeds = STRATEGIES, RUN_SEEDS
        out_file = os.path.join(data_dir, 'active_learning_results.json')
        print(f"\n=== ماتریس کامل: {strategies} × seeds {seeds} × بودجه‌های {budgets} ===\n")

    results = []
    if mode == 'hybrid' and os.path.exists(out_file):
        with open(out_file, encoding='utf-8') as f:
            results = json.load(f)
        results = [r for r in results if r['strategy'] != 'entropy_random']
        print(f"{len(results)} رکورد موجود بارگذاری شد؛ نتایج جدید افزوده می‌شود.")
    for strategy in strategies:
        for run_seed in seeds:
            if not run_active_learning(strategy, run_seed, budgets, ctx,
                                       results, out_file, t0):
                break

    total_min = (time.time() - t0) / 60
    print(f"\nنتایج در '{out_file}' ذخیره شد. زمان کل: {total_min:.1f} دقیقه.")

    if mode == 'pilot' and len(results) >= 2:
        lo, hi = results[0], results[-1]
        print("\n--- خلاصه پایلوت ---")
        for rec in (lo, hi):
            print(f"  {rec['n_labeled']:>6,} برچسب ({rec['pct_of_pool']:.2f}% مخزن) → "
                  f"HR@10 = {rec['HR@10'] * 100:.2f}%  =  {rec['pct_of_ceiling']:.1f}% سقف "
                  f"| {rec['distinct_users']:,} کاربر | {rec['train_sec']:.0f}s آموزش")
        span = hi['pct_of_ceiling'] - lo['pct_of_ceiling']
        print(f"  گستره منحنی بین دو سر بودجه: {span:.1f} واحد درصدِ سقف")
        if hi['pct_of_ceiling'] > 95:
            print("  ⚠ بودجه بالا تقریباً به سقف رسیده — پنجره بودجه را پایین بیاورید.")
        if span < 5:
            print("  ⚠ منحنی تقریباً مسطح است — راهبردها قابل تفکیک نخواهند بود.")


if __name__ == '__main__':
    flags = [a for a in sys.argv[1:] if a.startswith('--')]
    if '--pilot' in flags:
        main('pilot')
    elif '--full' in flags:
        main('full')
    elif '--hybrid' in flags:
        main('hybrid')
    else:
        print("استفاده:")
        print("  python active_learning_experiment.py --pilot")
        print("  python active_learning_experiment.py --full")
        print("  python active_learning_experiment.py --hybrid")
