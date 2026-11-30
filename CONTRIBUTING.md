# Contributing

Bug reports that name the cover, the mode (DEPTH or COLOR) and your browser are the most useful thing you can send.

## Set up

There is no build step. Serve the folder and open it:

```sh
python3 -m http.server 8794 --bind 127.0.0.1
# or double-click start.command on macOS
```

Opening `index.html` straight from Finder does not work, because browsers block module scripts on `file://`.

## Before a pull request

```sh
node test/layers.test.mjs
```

| File | Holds |
|---|---|
| `catalog.js` | iTunes collection IDs for albums and singles |
| `layers.js` | Pure pixel code: color k-means, depth bands, masks. Tested. |
| `app.js` | Grid, routing and the three.js viewer |
| `style.css` | All styling |

Never commit cover art or other copyrighted images. Do not add GPL, LGPL or AGPL code or dependencies. Keep pull requests small and focused.
