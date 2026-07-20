# Module 8 — Developer Guide

## Layout

```
loan_ai/dashboard/
├── app.py            entry point: page config, session init, CSS, navigation.run()
├── navigation.py      st.navigation([st.Page(page.render, url_path=..., ...) for ...])
├── theme.py            brand colors, CSS injection, Plotly template per theme mode
├── state.py              typed st.session_state accessors -- the only file allowed
│                         to touch st.session_state directly
├── utils.py                the only file allowed to load a config/report file or call
│                           Module 3-7 code; every function is st.cache_resource/cache_data
├── pages/                   one render() function per page, no other public API
└── components/                cards.py, charts.py, forms.py, gauges.py, tables.py, sidebar.py
```

## Adding a new page

1. Create `pages/my_page.py` with a single `def render() -> None:` function. Only import
   from `loan_ai.dashboard.{state,utils}` and `loan_ai.dashboard.components.*` -- never
   call a Module 3-7 function or read a file directly (add a `utils.py` function instead,
   so it's cached and reusable).
2. Register it in `navigation.py`: add `st.Page(my_page.render, title=..., icon=..., url_path=...)`.
   **`url_path` is required** -- every page function is conventionally named `render`, so
   Streamlit's inferred-from-callable-name pathname would collide across pages without
   an explicit, unique `url_path` (this broke the app on first boot during development;
   see `docs/dashboard_architecture.md`).
3. Add an `AppTest.from_function`-based test in `tests/unit/dashboard/test_pages.py`
   (see "Testing a page" below).

## Adding a new chart/gauge/card

Add the function to the matching file in `components/` (`charts.py` for Plotly figures,
`gauges.py` for indicator gauges, `cards.py` for HTML metric cards). Signature convention:
plain data in (arrays, DataFrames, dicts already computed by `utils.py`), a `go.Figure` or
`None` (renders directly) out -- never load data or call Module 3-7 code from a component.

## Adding a new cached data source

Add a function to `utils.py`:

```python
@st.cache_data(show_spinner=False)   # or st.cache_resource for configs/model objects
def get_my_thing() -> MyType:
    ...
```

If the function needs the `LoanExplainer` or another unhashable object as an argument,
name that parameter with a **leading underscore** (`_explainer`) -- Streamlit's cache
skips hashing underscore-prefixed parameters, which is required for any function taking
a fitted model/pipeline as an argument (see `_cached_explain_applicant` for the pattern).

## Adding a new session-state field

Add a constant + default in `state.py`'s `_DEFAULTS` dict, plus typed getter/setter
functions. Never call `st.session_state[...]` from a page or component directly.

## Testing a page

Every page test in `tests/unit/dashboard/test_pages.py` follows this shape (required by
`AppTest.from_function`, which executes the function's *source*, so it must be fully
self-contained -- no closures over outer variables, all imports inside the function body):

```python
def test_my_page_renders_without_exceptions() -> None:
    def script() -> None:
        import sys
        sys.path.insert(0, r"<project root>")
        from loan_ai.dashboard import state
        from loan_ai.dashboard.pages import my_page

        state.init_session_state()
        my_page.render()

    at = AppTest.from_function(script, default_timeout=180)
    at.run()

    assert not at.exception
```

Run the whole dashboard suite with `python -m pytest tests/unit/dashboard -q`. It runs
against the **real** Stage B artifacts on disk (not synthetic data) -- there is nothing
meaningful to fake for a presentation-layer test, and `st.cache_resource` means the
assistant/model is only built once across the whole test session (~10s first test, ~1-2s
each after).

For simulating user interaction (button clicks, form submission), use AppTest's element
accessors after the first `.run()`, e.g. `at.button[0].click().run()` or
`at.number_input[0].set_value(5_000_000).run()`.

## Code style

- `ruff format` then `ruff check --fix` before committing (matches the rest of the repo;
  `pyproject.toml` sets line-length 100).
- No comments explaining *what* a line does; only *why*, when non-obvious (matches the
  whole project's house style -- see `README.md`).
- Never import a Module 3-7 function directly into a `pages/*.py` file if a `utils.py`
  wrapper already exists for it -- add one if it doesn't, to keep caching centralized.

## Common pitfalls (found during this module's development)

- **Page routing collisions**: every `render()` function shares its name across all 9
  page modules -- always pass an explicit `url_path` to `st.Page(...)`.
- **`sys.path` + E402**: `ruff`'s E402 rule tolerates a single inline
  `sys.path.insert(0, str(Path(__file__).resolve()....))` statement before the import
  block, but flags it if you first assign the path to an intermediate variable. Keep the
  `sys.path.insert` as one inline statement (see `app.py`), and recompute any `Path`
  constant you need later, after the imports.
- **`st.form` for slow/expensive inputs**: any input that triggers a real computation
  (the applicant intake form, the What-If sliders) is wrapped in `st.form` with a
  submit button, so dragging a slider never re-runs the pipeline until the user is
  actually ready -- this is what "minimize page reloads" means concretely here.
