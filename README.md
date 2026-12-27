<img src="docs/media/header.webp" width="100%" alt="DoodleBook. Turns a child’s drawing into an illustrated storybook.">

DoodleBook turns a child's drawing into an illustrated story. It reads the story aloud and makes a matching colouring book to print.

**[Make a book](https://huggingface.co/spaces/build-small-hackathon/DoodleBook)** · [How it was built](docs/blog.md)

## How it works

<img src="docs/media/how-it-works.webp" width="100%" alt="Draw: Upload or photograph a drawing. Write: A small language model writes the story. Paint: Each page keeps the same character. Read: A voice reads it. A colouring book comes too.">

## From one drawing

<img src="docs/media/story.webp" width="100%" alt="Three story pages with the same orange cat: on a roof at night, finding a fallen star in a garden, and comforting the star">

<sub>Pages 1 to 3 of the sample book, <i>Ziggy and the Little Lost Star</i>.</sub>

- Stories of 6 to 10 pages
- Several reading voices, or your own from a short recording
- Two PDFs: the story and the colouring book

## The three models

| Job | Model |
|---|---|
| Story | MiniCPM5-1B |
| Pictures | FLUX.2-klein-4B |
| Voice | VoxCPM2 |

About 7 billion parameters in total.

---

Built for the Build Small Hackathon, June 2026. [Apache-2.0](LICENSE)

<sub><a href="docs/README_previous.md">Earlier version of this page</a></sub>
