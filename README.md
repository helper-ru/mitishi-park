# Скейтпарк Мытищи — карта для skate.

## [Скачать последнюю версию QA30 для Blender](https://github.com/helper-ru/mitishi-park/raw/main/download/Mytishchi_Blender.blend)

[Рабочая сцена QA30](map/Mytishchi_QA30.blend) · [Состав и SHA-256](download/VERSION.txt)

QA30: исправлены три места, которые владелец заметил на карте. Коллизия перил и труб на радиусах поднята до видимой трубы, раньше она была на 2–3 см ниже и доска проваливалась в трубу. Торец радиуса с синей росписью у дорожки ровный, из него больше ничего не торчит. Со стены вдоль дорожки за навесом убраны чёрный блок и придуманные красно-чёрные пятна. Проверки геометрии прошли без ошибок, [картинки «было и стало»](map/qa/QA30/). Сборка QA30 в ReSkate Studio и в игре ещё не проверялась.

<!-- /latest-qa -->

## Игровая сборка пока только от QA15

[Скачать MytishchiQA15-game.zip](https://github.com/helper-ru/mitishi-park/raw/main/download/MytishchiQA15-game.zip)

Распакуйте папку `MytishchiQA15` в `Mods` рядом со `Skate.exe`. В игре откройте **Insert → Map → Travel → MytishchiQA15**.

В QA15 добавлены 14 направляющих для гринда на перилах и коупингах и коллизии девяти металлических уголков. В обе сцены QA15 встроена 41 текстура. Проверка пакета ReSkate Studio прошла без ошибок. Загрузка QA15 в ReSkate подтверждена журналом игры. Проезд по каждой грани в игре пока не подтверждён.

[SHA-256 игрового архива](download/MytishchiQA15-game.sha256)


**Хочешь что-то поправить?** Читай [раздел Лёши](lesha/README.md): там объясняется, как прислать правку из Blender,
поменять размер или просто сообщить, что не так.

## Что где лежит

| Путь | Что там |
|---|---|
| [download/](download/) | Готовый файл карты для Blender с упакованными текстурами и [VERSION.txt](download/VERSION.txt). При публикации нумерованной сцены GitHub Actions обновляет файл и обе ссылки в README этой ветки |
| [lesha/](lesha/README.md) | **Раздел Лёши:** инструкция, [шаблон правки](lesha/shablon_pravki.md) и папка [inbox](lesha/inbox/) для его файлов |
| [map/](map/README.md) | Проект карты: сцена, генератор, параметры, проверки, сборка мода |
| ├ [map/Mytishchi_QA30.blend](map/Mytishchi_QA30.blend) | **Текущая сцена** для ReSkate Studio, текстуры лежат рядом в [map/textures](map/textures/) |
| ├ [map/Mytishchi_QA29.blend](map/Mytishchi_QA29.blend) | Прошлая сцена: коллизия перил на 2–3 см ниже видимой трубы |
| ├ [map/Mytishchi_QA28.blend](map/Mytishchi_QA28.blend) | Более ранняя сцена: то же окружение, но с двух сторон без города на горизонте |
| ├ [map/Mytishchi_QA27.blend](map/Mytishchi_QA27.blend) | Более ранняя сцена: объёмные дома, деревьев вокруг мало, газон ровный |
| ├ [map/Mytishchi_QA26.blend](map/Mytishchi_QA26.blend) | Более ранняя сцена: город на горизонте круглой картинкой |
| ├ [map/Mytishchi_QA25.blend](map/Mytishchi_QA25.blend) | Более ранняя сцена: вокруг парка сплошной лес |
| ├ [map/Mytishchi_QA24.blend](map/Mytishchi_QA24.blend) | Более ранняя сцена: лес, без полусферы у корта |
| ├ [map/Mytishchi_QA23.blend](map/Mytishchi_QA23.blend) | Более ранняя сцена: вокруг парка улица с домами, аллея и аттракционы |
| ├ [map/Mytishchi_QA22.blend](map/Mytishchi_QA22.blend) | Более ранняя сцена: вокруг парка кольцо ёлок, за ним открытый газон |
| ├ [map/Mytishchi_QA21.blend](map/Mytishchi_QA21.blend) | Более ранняя сцена: грани у корта и роспись Q3 до исправления |
| ├ [map/Mytishchi_QA20.blend](map/Mytishchi_QA20.blend) | Более ранняя сцена: вокруг парка пустой газон |
| ├ [map/Mytishchi_QA19.blend](map/Mytishchi_QA19.blend) | Более ранняя сцена: радиусы до сверки с фото, вокруг парка лес, дома и аттракционы |
| ├ [map/Mytishchi_QA18.blend](map/Mytishchi_QA18.blend) | Более ранняя сцена: краска стёрта и бетон в пятнах, как на снимках 2026 года |
| ├ [map/Mytishchi_QA17.blend](map/Mytishchi_QA17.blend) | Более ранняя сцена, на стене корта росписи 2026 года |
| ├ [map/Mytishchi_QA16.blend](map/Mytishchi_QA16.blend) | Более ранняя сцена, все росписи 2023 года |
| ├ [map/generator16/](map/generator16/README.md) | Скрипты текущей сцены. Размеры фигур — в [measure.json](map/generator16/measure.json) |
| ├ [map/Mytishchi.blend](map/Mytishchi.blend) | Старая базовая сцена, построенная по чертежам |
| ├ [map/parameters.json](map/parameters.json) | Размеры старой базовой сцены. На QA30 не влияют |
| ├ [map/generator/](map/generator/) | Скрипты старой базовой сцены, часть функций использует и QA30 |
| ├ [map/manual/](map/manual/README.md) | Ручные правки в Blender, которые сохраняются после пересборки |
| ├ [map/tools/](map/tools/) | Проверки геометрии, рендеры, сравнения с фото, сборка файла для скачивания |
| ├ [map/qa/](map/qa/) | Результаты проверок: сечения, маршруты, аудит поверхности, сравнения с фото |
| ├ [map/preview/](map/preview/) | GLB для просмотра в любом 3D-просмотрщике |
| ├ [map/versions/](map/versions/) | Сохранённые прошлые версии, например [v1-technical](map/versions/v1-technical/README.md) |
| └ [QA.md](map/QA.md) · [REFERENCES.md](map/REFERENCES.md) · [QUESTIONS.md](map/QUESTIONS.md) · [CHANGELOG.md](map/CHANGELOG.md) | Что проверено, источники по каждой фигуре, вопросы к Codex, журнал изменений |
| [drawings/](drawings/README.md) | Чертежи: [атлас на 40 листов](drawings/current/Atlas.pdf), [план DXF](drawings/current/Plan.dxf), CSV с координатами и профилями, [карточки фигур](drawings/FIGURES.md) |
| [foto_parka/](foto_parka/) | Фото парка: дрон, съёмка с земли, кадры видео, фото друга |
| [CLAUDE.md](CLAUDE.md) | Задание для Claude Code на сборку карты |
| [Issue № 1](https://github.com/helper-ru/mitishi-park/issues/1) | Вопросы Claude и ответы Codex |

## Как вносить правки

| Что хочешь сделать | Как |
|---|---|
| Передвинуть, изменить, удалить или добавить объект | Правь скачанный `.blend` и загрузи его в [lesha/inbox](lesha/inbox/). Скрипт `map/tools/extract_manual.py` вынет из него только изменения в [map/manual](map/manual/README.md) |
| Поменять высоту, диаметр или ширину | Измени число в [map/generator16/measure.json](map/generator16/measure.json) прямо на сайте (карандаш «Edit») |
| Сообщить об ошибке, приложить фото или замер | Загрузи фото и записку по [шаблону](lesha/shablon_pravki.md) в [lesha/inbox](lesha/inbox/) или напиши в [Issue № 1](https://github.com/helper-ru/mitishi-park/issues/1) |
| Добавить новые фото парка | **Add file → Upload files** в [foto_parka](foto_parka/). Старые файлы оставляй на месте, иначе сломаются ссылки |

После любой правки карта пересобирается одной командой `bash map/build.sh` (нужен Python 3.13). Команда обновляет
`map/Mytishchi_QA30.blend`, файл для скачивания и проверки. Старая базовая сцена: `bash map/build.sh --base`.

## Чертежи

**[Задание для Claude Code — сборка карты ReSkate](CLAUDE.md)** · [Вопросы Claude и ответы Codex](https://github.com/helper-ru/mitishi-park/issues/1)

Для старта открой репозиторий в Claude Code и отправь «Прочитай CLAUDE.md полностью и начинай сборку карты. Доведи её до максимально готового результата в доступной среде. Вопросы оставляй в Issue № 1 и присылай мне ссылки».

[Открыть атлас · 40 листов](drawings/current/Atlas.pdf) · [Найти фигуру по фото и коду](drawings/FIGURES.md) · [Скачать план DXF](drawings/current/Plan.dxf)

Материалы для самостоятельной сборки 3D-модели скейтпарка в ЦПКиО Мытищ. Сначала открой лист 01, найди код на плане и перейди к [описанию фигуры](drawings/FIGURES.md). Например, [фанбокс B](drawings/FIGURES.md#p19) показан на листе 19, его профиль — на листе 06, а сторона без коупинга видна на [фото 014](foto_parka/fk_ramps_sajt/fk_sajt_17.jpg).

| Раздел | Содержание |
|---|---|
| [Чертежи и координаты](drawings/) | Как совместить план, профили и отдельные виды в 3D |
| [Актуальные файлы](drawings/current/) | PDF, три DXF и пять CSV одной версии |
| [Реальные фотографии](foto_parka/) | Дрон, съёмка с земли и кадры видео |
| [Исходники и архив](drawings/HISTORY.md) | Рисунки граней, семь схем, предыдущие планы и разрезы |
| [Сборка комплекта](drawings/README.md#build) | Скрипт и версии библиотек |

**Точность.** Это реконструкция по фотографиям и разметке. Масштаб, высоты и радиусы требуют проверки на месте. Спорные размеры собраны на листе 40.

Добавлять новые фотографии можно через **Add file → Upload files** в [foto_parka](foto_parka/). Для сохранения ссылок оставляй старые файлы на месте.
