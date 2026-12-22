# Data

Three small datasets are bundled, so the course works without a connection after the install.
`SHA256SUMS` holds the checksum of each file, and a test compares them.

| File | Content | Source | Licence |
|---|---|---|---|
| `penguins.csv` | 344 penguins of 3 species: bill, flipper, weight, island, sex, year | [palmerpenguins](https://allisonhorst.github.io/palmerpenguins/), copied unchanged | [CC0](https://creativecommons.org/publicdomain/zero/1.0/) |
| `digits.npz` | 5,620 handwritten digits, 8 × 8 pixels, values 0 to 16 | [UCI: Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `authors.tsv` | 4,000 sentences from two novels, with the author | Project Gutenberg [1342](https://www.gutenberg.org/ebooks/1342) and [1661](https://www.gutenberg.org/ebooks/1661) | The novels are in the public domain in the USA. In other countries, check your local law. |

## Credits

- **Penguins**: Horst AM, Hill AP, Gorman KB (2020). *palmerpenguins: Palmer Archipelago
  (Antarctica) penguin data*. R package. The measurements were made by Dr. Kristen Gorman and
  the Palmer Station, Antarctica LTER.
- **Digits**: Alpaydin, E. and Kaynak, C. (1998). *Optical Recognition of Handwritten Digits*.
  UCI Machine Learning Repository. [doi:10.24432/C50P49](https://doi.org/10.24432/C50P49).
  Change: we stored the numbers in NumPy format. The training and test split is the original
  one: 30 people wrote the training digits and 13 other people wrote the test digits.
- **Sentences**: Jane Austen, *Pride and Prejudice* (1813), and Arthur Conan Doyle, *The
  Adventures of Sherlock Holmes* (1892). Change: we removed headings and illustration notes,
  split the text into sentences of 6 to 30 words, and took 2,000 from each book at random.

## Rebuild the files

```bash
uv run python scripts/fetch_data.py
```

The script downloads each source, checks its SHA-256 before opening it, builds the files again
and compares them with the bundled ones. Project Gutenberg sometimes publishes a corrected
edition. Then the checksum does not match and the script stops. The bundled file still works.
