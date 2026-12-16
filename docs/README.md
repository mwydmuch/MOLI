# MOLI documentation

Start with the [overview](intro/overview.md) and [quick start](intro/quick_start.md),
or open the [short usage notebook](../short_usage_guide.ipynb).
The [API pages](api/) use Sphinx to include the documentation from MOLI's
Python modules.

## Build locally

From the repository root with Python 3.12 or later, install the package
and the documentation tools into the same environment.

```sh
python -m pip install -e . -r docs/requirements.txt
python -m sphinx -W --keep-going -b html docs docs/_build/html
```

Open `docs/_build/html/index.html` in a browser. For subsequent builds,
you can also run `make -C docs html` or `docs\make.bat html` on Windows.

The source pages use [MyST Markdown](https://myst-parser.readthedocs.io/).
Edit the examples in `intro/` and `api/`, the navigation in `index.md` and
the reference text in the Python docstrings. The notebook download comes
from the repository root.

GitHub Actions checks the HTML build on pushes and pull requests.
[Read the Docs](https://docs.readthedocs.com/platform/stable/config-file/v2.html)
uses the repository's [configuration](../.readthedocs.yaml) when the project
is connected.
