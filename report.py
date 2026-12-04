#!/usr/bin/env python3
"""Generate the submission report from measured JSONL, without third-party packages."""
import argparse
import json
import re
import statistics as st
from pathlib import Path
from benchmark import summarize


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                       "| " + " | ".join("---" for _ in headers) + " |"] +
                      ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def build(out):
    summary, raw = summarize(out)
    meta = json.loads((out / "metadata.json").read_text())
    get = lambda kv, case: next(r for r in summary if r["kv"] == kv and r["case"] == case)
    assert len(summary) == 10, "Incomplete main grid"
    assert len(raw) == 54, "Expected 48 main requests + 6 cache requests"
    for r in summary:
        assert r["repeats"] == 3
        assert r["requests"] == 3 * r["concurrency"]
    med = lambda r, metric: r[f"{metric}_median"]
    lines = ["# ДЗ №7. Инференс Qwen2.5 на MacBook Air M4", "",
             "## Условия", "",
             "Реальные локальные измерения 04.12.2026. Модель **Qwen2.5 3B Instruct**, "
             "3.09B параметров, веса **Q4_K_M**, GGUF из локального хранилища Ollama. "
             "Два ряда сравнивают тип KV-кеша **f16 / q8_0**; квант весов не меняется.", "",
             f"Файл: `{meta['model_file']}`. Размер: {meta['model_bytes']:,} байт. "
             f"SHA-256: `{meta['model_sha256']}`.", "",
             f"Движок: `{meta['engine'].replace(chr(10), '; ')}`. Python {meta['python']}.", "",
             "MacBook Air M4: 10 CPU-ядер (4 производительных + 6 энергоэффективных), "
             "8 GPU-ядер, 16 GiB общей памяти; macOS 15.2. "
             "Metal, 37/37 слоёв на GPU, Flash Attention включён в обоих рядах.", "",
             "Параметры: `-ngl 99 -fa on -t 4 -tb 4 -b 2048 -ub 512 --cache-ram 0 "
             "--no-kv-unified`. KV: `-ctk f16 -ctv f16` либо `-ctk q8_0 -ctv q8_0`. "
             "`-np` = 1/2/3, `-c` = 4096 × число слотов; вместимость каждого слота постоянна. "
             "Точные команды всех запусков сохранены в `results/metadata.json`.", "",
             "Температура 0, seed 42, выход фиксируется `ignore_eos=true`. "
             "Вход передаётся готовыми ID токенов без chat-шаблона: ровно 100/3072 токена. "
             "Все точки основной сетки меняют относительно baseline одну ось. "
             "По 3 повтора на точку, 6/9 запросов для конкурентности 2/3. "
             "Перед точкой новый сервер и прогрев посторонним промптом; загрузка модели не входит в метрики. "
             "В основной сетке `cache_prompt=false`.", "",
             "## Таблица медиан", "",
             "TTFT и TPOT в мс, полная задержка в секундах. Output tok/s включает prefill; "
             "decode tok/s описывает генерацию после первого токена. RSS — медиана пиков памяти процесса "
             "в группах запросов, MiB. Суммарная скорость — медиана throughput трёх групп.", ""]
    lines.append(table(["KV", "Точка", "Вход", "Выход", "Паралл.", "TTFT, мс", "TPOT, мс",
                        "Задержка, с", "Output tok/s", "Decode tok/s", "Σ tok/s", "RSS, MiB"],
                       [[r["kv"], r["case"], r["input_tokens"], r["output_tokens"], r["concurrency"],
                         f"{med(r,'ttft_ms'):.1f}", f"{med(r,'tpot_ms'):.2f}",
                         f"{med(r,'latency_ms')/1000:.3f}", f"{med(r,'output_tps'):.2f}",
                         f"{med(r,'decode_tps'):.2f}", f"{r['batch_throughput_tps_median']:.2f}",
                         f"{med(r,'rss_peak_mib'):.1f}"] for r in summary]))
    lines += ["", "Средние и медианы всех метрик: `results/summary.csv`. "
              "Индивидуальные запросы: `results/requests.csv`; исходные SSE-события: `results/requests.jsonl`.",
              "", "## Перцентили при конкурентности", "",
              "p50/p95 по запросам трёх групп; линейная интерполяция. "
              "На 6/9 запросах p95 характеризует только эту небольшую выборку.", ""]
    lines.append(table(["KV", "Паралл.", "N", "TTFT p50/p95, мс", "TPOT p50/p95, мс", "Задержка p50/p95, с"],
        [[r["kv"], r["concurrency"], r["requests"],
          f"{r['ttft_ms_p50']:.1f} / {r['ttft_ms_p95']:.1f}",
          f"{r['tpot_ms_p50']:.2f} / {r['tpot_ms_p95']:.2f}",
          f"{r['latency_ms_p50']/1000:.3f} / {r['latency_ms_p95']/1000:.3f}"]
         for r in summary if r["concurrency"] > 1]))
    cache = [r for r in raw if r["case"] == "prompt_cache"]
    lines += ["", "## Отдельно: кеширование длинного промпта", "",
              "Новый сервер, один слот, `cache_prompt=true`. Первый повтор обрабатывает новый длинный вход; "
              "второй и третий повторяют те же 3072 токена. Во всех трёх выход равен 128 токенам. "
              "Кеширование подтверждается счётчиками сервера.", ""]
    lines.append(table(["KV", "Повтор", "TTFT, мс", "Задержка, с", "Кешировано токенов", "Обработано токенов"],
                       [[r["kv"], r["repeat"], f"{r['ttft_ms']:.1f}", f"{r['latency_ms']/1000:.3f}",
                         r["cached_tokens"], r["prompt_processed"]] for r in cache]))
    lines += ["", "## Разбор", ""]
    for kv in ("f16", "q8_0"):
        base, long, output = (get(kv, c) for c in ("baseline", "long_input", "long_output"))
        lines += [f"**{kv}: длина входа.** При увеличении входа со 100 до 3072 токенов TTFT "
                  f"вырос с {med(base,'ttft_ms'):.1f} до {med(long,'ttft_ms'):.1f} мс "
                  f"(×{med(long,'ttft_ms')/med(base,'ttft_ms'):.2f}); "
                  f"полная задержка — с {med(base,'latency_ms')/1000:.3f} до "
                  f"{med(long,'latency_ms')/1000:.3f} с. TPOT: {med(base,'tpot_ms'):.2f} → "
                  f"{med(long,'tpot_ms'):.2f} мс. Это согласуется с ростом затрат prefill "
                  "и работы внимания при более длинном контексте.", "",
                  f"**{kv}: длина выхода.** При 128 → 512 выходных токенов задержка "
                  f"{med(base,'latency_ms')/1000:.3f} → {med(output,'latency_ms')/1000:.3f} с, "
                  f"TTFT {med(base,'ttft_ms'):.1f} → {med(output,'ttft_ms'):.1f} мс; "
                  f"скорость с учётом prefill {med(base,'output_tps'):.2f} → "
                  f"{med(output,'output_tps'):.2f} tok/s. TPOT "
                  f"{med(base,'tpot_ms'):.2f} → {med(output,'tpot_ms'):.2f} мс. "
                  + ("Доля затрат prefill на один выходной токен уменьшается, "
                     "и в этом ряду полная скорость растёт."
                     if med(output,'output_tps') > med(base,'output_tps') else
                     "Хотя доля prefill на один выходной токен уменьшается, "
                     "в этом ряду скорость падает на фоне роста TPOT. "
                     "Такое наблюдение не следует объяснять одной лишь амортизацией prefill.") , ""]
        for n in (2, 3):
            parallel = get(kv, f"parallel_{n}")
            lines += [f"**{kv}: {n} параллельных запроса.** Суммарная скорость "
                      f"{base['batch_throughput_tps_median']:.2f} → "
                      f"{parallel['batch_throughput_tps_median']:.2f} tok/s "
                      f"(×{parallel['batch_throughput_tps_median']/base['batch_throughput_tps_median']:.2f}), "
                      f"медианная задержка запроса {med(base,'latency_ms')/1000:.3f} → "
                      f"{med(parallel,'latency_ms')/1000:.3f} с, TPOT "
                      f"{med(base,'tpot_ms'):.2f} → {med(parallel,'tpot_ms'):.2f} мс. "
                      "Эти числа показывают соотношение производительности группы и стоимости "
                      "обслуживания отдельного запроса при совместном использовании GPU.", ""]
        c = sorted([r for r in cache if r["kv"] == kv], key=lambda r: r["repeat"])
        warm = st.median(r["ttft_ms"] for r in c[1:])
        lines += [f"**{kv}: эффект кеша.** TTFT первого длинного запроса "
                  f"{c[0]['ttft_ms']:.1f} мс, второго {c[1]['ttft_ms']:.1f} мс, "
                  f"третьего {c[2]['ttft_ms']:.1f} мс. Отношение первого к медиане повторных — "
                  f"×{c[0]['ttft_ms']/warm:.2f}. Сервер повторно использовал "
                  f"{c[1]['cached_tokens']}/{c[2]['cached_tokens']} токенов во втором/третьем запросе "
                  f"против {c[0]['cached_tokens']} в первом. Это прямое свидетельство повторного использования prefill.", ""]
    lines += ["**Сравнение типов KV-кеша.** Те же веса и одинаковая сетка:", ""]
    lines.append(table(["Точка", "TTFT f16/q8, мс", "TPOT f16/q8, мс", "Σ tok/s f16/q8", "Изменение Σ, %"],
        [[case, f"{med(get('f16',case),'ttft_ms'):.1f} / {med(get('q8_0',case),'ttft_ms'):.1f}",
          f"{med(get('f16',case),'tpot_ms'):.2f} / {med(get('q8_0',case),'tpot_ms'):.2f}",
          f"{get('f16',case)['batch_throughput_tps_median']:.2f} / {get('q8_0',case)['batch_throughput_tps_median']:.2f}",
          f"{100*(get('q8_0',case)['batch_throughput_tps_median']/get('f16',case)['batch_throughput_tps_median']-1):+.1f}"]
         for case in ("baseline", "long_input", "long_output", "parallel_2", "parallel_3")]))
    fbase, qbase = get("f16", "baseline"), get("q8_0", "baseline")
    lines += ["", f"На базовой точке суммарная скорость f16 равна "
              f"{fbase['batch_throughput_tps_median']:.2f} tok/s, q8_0 — "
              f"{qbase['batch_throughput_tps_median']:.2f} tok/s; TPOT соответственно "
              f"{med(fbase,'tpot_ms'):.2f} и {med(qbase,'tpot_ms'):.2f} мс. "
              "Уменьшение размера кеша не гарантирует ускорения: возможны дополнительные затраты "
              "преобразования квантованных данных и различия эффективности ядер. Это возможное "
              "объяснение, а не измеренный профиль вычислений. Фиксированный порядок рядов "
              "и неизмеренный нагрев также мешают отделить вклад формата от дрейфа производительности.", ""]
    buffers = {}
    for kv in ("f16", "q8_0"):
        log = (out / f"server_{kv}_baseline.log").read_text()
        buffers[kv] = float(re.search(r"MTL0 KV buffer size =\s+([\d.]+) MiB", log)[1])
        assert "offloaded 37/37 layers to GPU" in log
        assert "flash_attn            = enabled" in log
    lines += ["", f"**Память.** При одном слоте лог показывает KV-буфер "
              f"{buffers['f16']:.2f} MiB (f16) и {buffers['q8_0']:.2f} MiB (q8_0): "
              f"снижение на {100*(1-buffers['q8_0']/buffers['f16']):.1f}%. "
              "Это выделение под заданный контекст, оно не обязано меняться от фактической длины промпта. "
              "RSS процесса для короткого/длинного входа:", ""]
    lines.append(table(["KV", "RSS короткий, MiB", "RSS длинный, MiB", "Разница, MiB"],
        [[kv, f"{med(get(kv,'baseline'),'rss_peak_mib'):.1f}",
          f"{med(get(kv,'long_input'),'rss_peak_mib'):.1f}",
          f"{med(get(kv,'long_input'),'rss_peak_mib')-med(get(kv,'baseline'),'rss_peak_mib'):+.1f}"]
         for kv in ("f16", "q8_0")]))
    lines += ["", "RSS и выделение Metal — разные показатели; RSS из `ps` не следует интерпретировать "
              "как суммарную стоимость модели и GPU-буферов в общей памяти. "
              "Размеры буферов подтверждают экономию KV-памяти; изменение скорости в таблице "
              "описывает этот запуск и само по себе не доказывает превосходство одного формата во всех условиях.", "",
              "## Ограничения и воспроизводимость", "",
              "Три повтора — минимальный объём по заданию. Порядок фиксированный: сначала f16, потом q8_0. "
              "Температура SoC, фоновые процессы, режим питания и тепловой троттлинг не измерялись; "
              "поэтому небольшие различия нельзя уверенно приписать только KV-квантизации. "
              "MacBook Air охлаждается пассивно. Качество ответов и энергопотребление не оценивались. "
              "Повторяющийся вход и принудительная длина выхода задают синтетическую нагрузку.", "",
              "Формулы метрик и команды повторения находятся в README.md. "
              "Сырые данные позволяют проверить все числа. Бонус с другим квантом весов не выполнялся. "
              "q8_0 в данном отчёте — тип KV-кеша, а не весов.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--output", type=Path, default=Path("REPORT.md"))
    args = p.parse_args()
    args.output.write_text(build(args.results))
    print(args.output)
