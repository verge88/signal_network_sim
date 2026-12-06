# 5G SBA semantic consistency v3

This is the event-level implementation of the third research iteration.
It is additive: the legacy aggregate `5g/sba_sim_v1.py` remains the transport
world and scientific baseline, while `5g/sba_semantic_v3.py` adds the
protocol-semantic layer.

## New model

Trust domains:

- Consumer NF
- SCP
- NRF
- Producer NF
- NWDAF

Hard semantic facts:

- token authorization
- notification/subscription consistency
- slice authorization
- NRF discovery consistency
- procedure causality
- route consistency

The statistical channel is transport residual, fused by a robust median and
calibrated separately for each operational context.

`direct_allowed` is an explicit legitimate context, so the route invariant
checks policy consistency and does **not** equate "direct SBI" with an attack.

## Scientific contract

Compromise is a capability, not an anomaly. A compromised domain changes
telemetry only when `CompromiseMode.SUPPRESS` or `CompromiseMode.INJECT` is
explicitly requested. `PASSIVE` must be indistinguishable from the same benign
world without compromise.

The detector receives only observations and transport telemetry. It does not
consume `label`, `attack_family`, `hidden_calls`, or `compromised_domains`.

## Run

```powershell
python .\5g\run_semantic_v3.py --quick --seed 42
```

Fuller run:

```powershell
python .\5g\run_semantic_v3.py --seed 42 --calib-windows 240 --eval-windows 120 --hidden 40
```

Outputs:

- `summary.json`
- `fpr_by_context.csv`
- `per_attack.csv`
- `trust_domain_suppression.csv`

## Tests

```powershell
python -m unittest tests.test_sba_semantic_v3 -v
```

The regression suite checks direct-communication negative control, route
quorum, one-domain suppression, token/slice semantic gates, passive-compromise
null-world equivalence, and null AUC.

## Next validation step

The semantic-observation miss/false-evidence probabilities are still synthetic.
They should be calibrated against free5GC/Open5GS traces before interpreting
absolute Recall as a real-network estimate.

## Диагностика технических сбоев

Из корня репозитория запустите `python 5g/run_sba_diagnosis.py`. Команда
калибрует транспортный порог на штатных окнах и записывает матрицу ошибок и
счётчики по каждому сценарию и seed в `runs/sba_diagnosis/summary.json`.
По умолчанию используются seed 42 для калибровки и 101, 202, 303 для проверки.
Каждый из шести штатных контекстов присутствует в каждой серии по умолчанию.
В знаменатель полноты входят все окна соответствующего класса, включая
`undetermined`. Для перегрузки предусмотрены фиксированное правило и дополнительное правило
с калибровкой по каждой NF.

`SemanticSbaSimulator.generate_window(..., collect_health=True)` моделирует
счётчики за то же окно для конкретной NF. Аргумент `fault_family` включает
сбор автоматически. Вызов `diagnose(detector, window)` возвращает вердикт,
исходную тревогу детектора, причину решения и пары (NF, наблюдаемый сбой).

| Сбой | Свидетельства в одном окне для одной NF |
|---|---|
| Перезапуск NF | Не менее двух ответов 503 и прирост счётчика перезапусков |
| Перегрузка NF | Две ошибки 503 или более вместе с CPU от 85 % и очередью от 8 запросов. Также поддерживается индивидуальный профиль нагрузки, описанный ниже |
| Отставание реплики NRF | Кворум обнаружил рассогласование discovery, возраст неприменённого обновления профиля той же NF от 5 с |
| Недоступность зависимости NF | Независимая проба зависимости завершилась ошибкой. В том же окне у той же NF как минимум три исхода `502`, `503`, `504` или `timeout` в сумме составляют от 25 % запросов |

Для индивидуального профиля нужны как минимум 100 доступных штатных измерений
конкретной NF. При калибровке фиксируются 80-й процентиль загрузки CPU и
99-й процентиль длины очереди. Дополнительное правило требует одновременно
достижения порога CPU, превышения порога очереди и не менее трёх ответов 503,
составляющих от 25 % всех запросов к той же NF в окне. При короткой истории
действует фиксированное правило. Пропущенные измерения не восстанавливаются.

Для парного сравнения обе версии используют одни и те же события и одно решение
семантического детектора. В отчёте `paired_decisions` показывает, сколько окон
перешло из каждого прежнего класса в каждый новый. Для технических сбоев также
записывается число точных диагнозов каждой версии. Команда для отдельной
проверочной серии:

```bash
python 5g/run_sba_diagnosis.py --compare-fixed --calibration-seed 81 --calibration-windows 180 --seeds 307 401 509 617 719 --normal-windows 240 --windows 24
```

Вердикт `attack_suspected` означает, что кворум обнаружил признаки нарушения
семантики. При рассогласовании только discovery требуется также доступное
независимое измерение состояния реестра для затронутой NF. При противоречии
свидетельств, изолированной транспортной тревоге или недостатке наблюдений
модель возвращает `undetermined`. Штатная высокая загрузка или плановый
перезапуск без деградации обслуживания сами по себе не вызывают тревогу.
Поля сценария, класс и seed доступны генератору и оценке. Решение основывается
на наблюдениях. `technical_fault` описывает наблюдаемый механизм отказа.
Например, перезапуск из-за действий оператора и перезапуск из-за атаки могут
оставить одинаковую телеметрию.

Эксперимент использует синтетические показания независимого мониторинга.
Вероятность отсутствия показания составляет 8 % на NF за окно. Для применения
на Open5GS понадобятся измерения этих показателей и отдельная проверка порогов.

Регрессионные тесты: `python -m unittest discover -s tests -p "test_sba*.py" -v`.

Проба зависит от состояния обслуживающей NF зависимости и моделируется отдельно
от клиентских ответов, с пропусками и ошибками измерения. Ответы `503`, уже
объяснённые перезапуском или перегрузкой, исключаются из числа свидетельств
отказа зависимости. Окно с одной неудачной
пробой без деградации обслуживания само по себе считается штатным при наличии
остальных наблюдений. При противоречии с семантическим кворумом или другим
наблюдаемым механизмом сбоя возвращается `undetermined`. Исходная тревога
и все подтверждённые признаки сохраняются.

## GitHub Actions

Workflow **5G SBA incident diagnosis** запускает тесты кворума и диагностики
и публикует два JSON-отчёта в артефакте `5g-sba-diagnosis`. На пяти проверочных
seed одна версия использует независимую пробу, а другая обрабатывает те же
окна и тот же результат кворума без этой пробы. Для каждого класса и seed
в отчёте приведены исходные срабатывания кворума или транспортного канала,
переходы между вердиктами и число точных диагнозов. Проверка падает при
потере прежнего вердикта об атаке в окне атаки, снижении числа точных диагнозов
для ранее известных сбоев, новом ложном инциденте в штатном окне,
подозрении на атаку в сценарии отказа зависимости или отсутствии
прироста точной диагностики этого отказа на любом проверочном seed.

```bash
python 5g/run_sba_diagnosis.py --verify-dependency --calibration-seed 83 --calibration-windows 180 --seeds 1301 1423 1481 1543 1601 --normal-windows 120 --windows 24
```

## Проверка на сбоях за пределами известных типов

Команда `python 5g/run_sba_unknown_faults.py` сравнивает две версии диагностики
на одних и тех же окнах. Калибровка проводится на 180 штатных окнах. Четыре
новых типа вводятся только при оценке: ошибка базы данных (`500`), отсутствие
ответа до истечения тайм-аута (`timeout`), тайм-аут шлюза (`504`) и недоступность
зависимости (`503`) без намеренного отказа независимой пробы. Для каждого окна
симулятор выбирает одну NF и меняет исход части обращений к ней. Метки типа
используются только для генерации и подсчёта результатов. Дополнительно
проверяются известные сбои, штатные окна и штатные окна с одной или двумя
добавленными ошибками.

Новый признак деградации срабатывает, когда для одной NF в окне зарегистрированы
как минимум три ответа `5xx` (кроме `503`) или тайм-аута в сумме, и они
составляют не менее 25 % её запросов. При одном таком признаке вердикт
`undetermined` сопровождается причиной `unexplained_service_degradation`.
Ответы `503` учитываются правилами известных типов сбоев. При наличии
признаков известного сбоя и дополнительных необъяснённых ошибок вердикт
становится неопределённым с сохранением диагностических свидетельств.

Отчёт `runs/sba_unknown_faults/summary.json` содержит переходы между классами,
причины новых решений и присвоенные известные диагнозы по каждому seed и
сценарию. Смена `normal` на `undetermined` означает, что детектор заметил
необъяснённую деградацию. Одинаковые наблюдения могут возникать при разных
первопричинах. Эксперимент моделирует исходы запросов и не измеряет случаи,
когда задержки растут, но запросы продолжают завершаться успешно.
