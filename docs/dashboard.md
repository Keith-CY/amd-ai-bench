# What a run looks like

All but the last two pictures were captured from a real terminal on the reference host, a Radeon 8050S with 96 GiB. The colours are the terminal's own.

Before a run, a page shows what will be measured and how long it takes. `a` adds a model file or a Hugging Face model, `e` adds a llama.cpp build of your own or a server that is already running:

![The plan page](screenshots/plan.png)

During a run: the steps of the current model, tokens per second, one row per simulated user, the GPU counters, what the engine did and the text being written:

![The live dashboard with eight users](screenshots/live.png)

A server you started is measured the same way. Here Ollama, left at its defaults, answers one user at a time:

![A run against Ollama](screenshots/server.png)

The image test has its own view: one row per picture, the denoising step of the one being drawn, steps per second and the prompt.

![The image generation view](screenshots/image.png)

Every other test puts its own rows where the users were: the wait at each input size, cold and cached; the speed kept during a soak; right answers per subject; each arrival rate of the open-loop test; each turn of a chat; each setting of a scan; each batch of an embedding model. When a test ends, its one number stays on the steps list, and the summary page says it in a sentence.

![The quality test](screenshots/quality.png)

![The soak test](screenshots/soak.png)

![The chat test](screenshots/chat.png)

![The summary after those tests](screenshots/summary-tests.png)

A model on the NPU has its own counters. The NPU has no load figure, so the view shows whether it is powered on, with the GPU's load beside it: on an NPU run the GPU should stay idle.

![The NPU view](screenshots/npu.png)

After a run: the comparison, what is worth saying about it, and the files. `aab summary <run folder>` shows this page again.

![The summary page](screenshots/summary.png)

`card.svg` is written next to the report, 1200 by 675, for a post:

![The share card](screenshots/card.png)

The last two pictures use the made-up numbers of `aab demo`. A narrow or upright window gets the same boxes one under another, and `--theme score` and `--theme quiet` are two other looks ([score](screenshots/theme-score.png), [quiet](screenshots/theme-quiet.png)):

![The dashboard in a narrow window](screenshots/narrow.png)

The dashboard needs a terminal of at least 80 by 22 characters, or 60 by 30 for an upright window. At 116 columns or more the boxes sit side by side; in a narrower window of 30 rows or more they are stacked; otherwise the quiet look is used. Text in a terminal is drawn by the terminal, so it is as sharp as the screen. `q` stops after the current model, `t` switches the look, `o` hides the text. When output goes to a file or a pipe, or the window is smaller than that, the tool prints one plain line per result. When the tool is not the terminal's foreground job, for example under `timeout`, it draws but does not read keys. The dashboard redraws ten times a second on its own thread, and reads its sensors and moves its speed chart once a second; the request path only updates a few counters and never waits for a lock; its live figure is an on-screen estimate, and every reported number still comes from the request records.
