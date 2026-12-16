# Releasing MOLI on PyPI

The [release workflow](workflows/pypi-upload.yml) builds a source distribution
and wheel and checks both with Twine. Pushes to `master` and manual runs
only build and check the artifacts. Publishing a GitHub release also runs
the PyPI upload job.

## One-time setup

1. Create a GitHub Actions environment named `pypi` in the repository
   settings. Configure any desired deployment protections there.
2. On PyPI, [register a pending publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
   for the first release, or [add a publisher](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)
   in the existing project's publishing settings. Select GitHub and enter
   the values below.

| Field | Value |
| --- | --- |
| PyPI project | `moli-ml` |
| GitHub owner | `mwydmuch` |
| Repository | `MOLI` |
| Workflow filename | `pypi-upload.yml` |
| Environment | `pypi` |

Only the publish job has `id-token: write`. It downloads the two checked
distributions and uses [Trusted Publishing](https://docs.pypi.org/trusted-publishers/using-a-publisher/)
to authenticate with PyPI. No PyPI API token is needed.

## Release steps

1. Set `__version__` in [moli/__init__.py](../moli/__init__.py) to the
   new version. This is the version that goes into both distributions.
2. Check the tests, documentation and distribution build on the release
   commit. A manual workflow run lets you inspect the `distributions`
   artifact before publishing.
3. Tag that commit with the corresponding version and publish its GitHub
   release. Approve the `pypi` deployment if the environment requires it.
4. Check the publish job and the files on the project's PyPI page.
