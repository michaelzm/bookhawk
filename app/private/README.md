Your own sources, not part of the repository. Every `*.py` here with a function

    rating(title, author, isbn) -> {"rating": 4.2, "ratings": 1200, "rating_source": "...", "rating_url": "https://...",
                                    "genres": [...], "description": "...", "desc_source": "...", "cover_url": "https://..."} or None

is asked once per book. All keys are optional. Mind the terms of the site you ask.
