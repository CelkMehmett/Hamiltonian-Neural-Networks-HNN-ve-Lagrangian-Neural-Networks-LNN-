# Hamiltonian & Lagrangian Neural Networks — Finansal Uygulamalar

Kısa: Bu repo, Hamiltonian Neural Networks (HNN) ve Lagrangian Neural Networks (LNN) ile klasik sıralı modellerin (LSTM, GRU, Transformer, Neural SDE) finansal zaman serilerindeki performansını karşılaştırmak ve ilgili deney protokollerini paylaşmak amacıyla hazırlanmıştır.

## İçindekiler

- `hnn_finance.py` — HNN tabanlı model ve yardımcı fonksiyonlar
- `lnn_finance.py` — LNN tabanlı model ve yardımcı fonksiyonlar
- `benchmark_framework.py` — Karşılaştırma ve değerlendirme altyapısı
- `run_demo.py` — Hızlı demo (örnek veri ile temel akış)
- `demo.md` — Demo çıktıları ve beklenen sonuçlar
- `experimental_protocol.md` — Deney tasarımı ve yeniden üretilebilirlik notları
- `comprehensive_financial_dataset.npz` — (opsiyonel) örnek dataset

## Hızlı Başlangıç

1. Python 3.8+ kullanın.
1. Bağımlılıkları kurun:

```bash
pip install -r requirements.txt
```

1. Demoyu çalıştırın:

```bash
python run_demo.py
```

1. Tam bir benchmark çalıştırmak için `benchmark_framework` örneği kullanın (aşağıda bir örnek verilmiştir).

## Örnek: Basit Benchmark

```python
from benchmark_framework import BenchmarkFramework, BenchmarkConfig
import numpy as np

config = BenchmarkConfig(
    sequence_length=50,
    prediction_horizon=5,
    state_dim=5,
    n_epochs=100
)

data = np.random.randn(1000, 5)  # yer tutucu veri

framework = BenchmarkFramework(config)
results = framework.run_benchmark(data, save_path='results/')
framework.visualize_results(results)
```

![Performance heatmap](advanced_results/performance_heatmap.png)
**TR:** Performans ısı haritası — farklı modeller ve senaryolar arasındaki göreli başarıları gösterir.

**EN:** Performance heatmap — relative model performance across scenarios.

---

## Hamiltonian & Lagrangian Neural Networks — Financial applications

Short: This repository compares Hamiltonian Neural Networks (HNN) and Lagrangian Neural Networks (LNN) with classical sequential models (LSTM, GRU, Transformer, Neural SDE) on financial time-series tasks and provides reproducible experiment code and results.

## Quick start (EN)

1. Use Python 3.8+.
1. Install dependencies:

```bash
pip install -r requirements.txt
```

1. Run the demo:

```bash
python run_demo.py
```

1. Run a benchmark using `benchmark_framework` (example above).

## Representative figures

Performance heatmap (aggregate):

![Performance heatmap](advanced_results/performance_heatmap.png)

Risk-return scatter (sample):

![Risk return scatter](advanced_results/risk_return_scatter.png)
**TR:** Risk-getiri dağılımı — modellerin risk ve getiri ölçütlerindeki dağılımını gösterir.

**EN:** Risk-return scatter — distribution of models in risk vs. return space.

Per-ticker example (AAPL predictions):

![AAPL predictions](advanced_results/AAPL_predictions.png)
**TR:** AAPL için tahmin örneği — gerçek ve model tahminlerinin karşılaştırması.

**EN:** Example predictions for AAPL — comparison of true vs. predicted trajectories.

HNN vs LSTM demo snapshot:

![HNN vs LSTM demo](hnn_vs_lstm_demo.png)
**TR:** HNN vs LSTM demo görüntüsü — örnek eğitim/öngörü karşılaştırması.

**EN:** HNN vs LSTM demo snapshot — example training/prediction comparison.

## Temel Bulgular (özet)

- HNN ve LNN, enerji koruma özellikleri sayesinde bazı mean-reverting ve fizik kaynaklı süreçlerde istikrarlı sonuçlar gösterir.
- Transformer tabanlı modeller, karmaşık rejim geçişleri ve uzun bağımlılıklar için rekabetçi performans sergiler.
- Hibrit yaklaşımlar (HNN/LNN + stokastik terimler, adaptif damping) genellikle daha dengeli sonuç verir.

Detaylı sonuçlar ve tablolar için `advanced_results/` klasörüne bakınız.

## Katkıda Bulunma

1. Fork yapın.
2. Yeni bir branch oluşturun: `git checkout -b feature/xxx`.
3. Değişiklikleri commit edin.
4. Push edip bir pull request açın.

## Lisans

MIT — akademik kullanım ve yeniden üretilebilir araştırma amaçlı.

---

Son güncelleme: Ekim 2025
