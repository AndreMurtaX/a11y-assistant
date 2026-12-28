---
title: "WAI: Captions and subtitles"
source: https://www.w3.org/WAI/media/av/captions/
access: public
licence: "W3C Document License (https://www.w3.org/copyright/document-license-2023/)"
notice: "Copyright © 2026 World Wide Web Consortium. Status: updated 17 September 2024. Excerpts: wording unchanged, formatting simplified."
---

## Introduction

Who: Captions (also called “intralingual subtitles”) provide content to people who are Deaf and others who cannot hear the audio. They are also used by people who process written information better than audio.

What: Captions are a text version of the speech and non-speech audio information needed to understand the content. They are displayed within the media player and are synchronized with the audio.

Most are “closed captions” that can be hidden or shown by people watching the video. They can be “open captions” that are always displayed and cannot be turned off.

## Captions and Subtitles

The terms “captions” and “subtitles” are used for the same thing in different regions of the world. This resource uses:

- Captions for the same language as the spoken audio.
- Subtitles for spoken audio translated into another language.

Some regions use subtitles for both the same language as the audio and for the translation. Sometimes they are distinguished as intralingual subtitles (same language) and interlingual subtitles (different language).

Subtitles are implemented the same way as captions. Subtitles/interlingual subtitles are usually only the spoken audio (for people who can hear the audio but do not know the spoken language). They can be a translation of the caption content, including non-speech audio information.

Captions are needed for accessibility, whereas subtitles in other languages are not directly an accessibility accommodation.

## Live Captions

Live captions are usually done by professional real-time captioners or Communication Access Realtime Translation (CART) providers. Live captions can be done in-person or remotely. That is, the person doing the captioning/CART does not have to be at the same location as the live action; they can be doing the live captions by listening to the audio over a phone or Internet connection.

If you have live captions and you post a recording, you will probably need to do minor editing for accuracy.

This rest of this page addresses developing captions for pre-recorded media.

## Automatic Captions are Not Sufficient

Automatically-generated captions do not meet user needs or accessibility requirements, unless they are confirmed to be fully accurate. Usually they need significant editing.

There are tools that use speech recognition technology to turn a soundtrack into a timed caption file. For example, some common video websites provide automatic captions. However, often the automatic caption text is wrong and does not match the spoken audio — sometimes in ways that change the meaning (or are embarrassing). For example, missing just one word such as “not” can make the captions contradict the actual audio content.

Automatic captions can be used as a starting point for developing accurate captions and transcripts.

## Caption File Format

The most common format for captions on the web is WebVTT: The Web Video Text Tracks Format.

Other caption formats are: SRT and Timed Text Markup Language (TTML).

## Positioning and Styling Captions

There are options for authors to position and style captions. Support in browsers and other media players is inconsistent and sometimes unreliable. Most web videos just use the player’s default presentation style, which is usually white characters in a black box.

Some media players enable users to set preferences for how and where captions are displayed, including text style, text size, colors, and position of the captions.
