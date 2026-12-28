---
title: "WCAG 2.2: text alternatives, audio, contrast, focus, targets and authentication"
source: https://www.w3.org/TR/WCAG22/
access: public
licence: "W3C Document License (https://www.w3.org/copyright/document-license-2023/)"
notice: "Copyright © 2020-2024 World Wide Web Consortium. Status: W3C Recommendation 12 December 2024. Excerpts: wording unchanged, formatting simplified."
---

## Success Criterion 1.1.1 Non-text Content

(Level A)

All non-text content that is presented to the user has a text alternative that serves the equivalent purpose, except for the situations listed below.

Controls, Input:

If non-text content is a control or accepts user input, then it has a name that describes its purpose. (Refer to Success Criterion 4.1.2 for additional requirements for controls and content that accepts user input.)

Time-Based Media:

If non-text content is time-based media, then text alternatives at least provide descriptive identification of the non-text content. (Refer to Guideline 1.2 for additional requirements for media.)

Test:

If non-text content is a test or exercise that would be invalid if presented in text, then text alternatives at least provide descriptive identification of the non-text content.

Sensory:

If non-text content is primarily intended to create a specific sensory experience, then text alternatives at least provide descriptive identification of the non-text content.

CAPTCHA:

If the purpose of non-text content is to confirm that content is being accessed by a person rather than a computer, then text alternatives that identify and describe the purpose of the non-text content are provided, and alternative forms of CAPTCHA using output modes for different types of sensory perception are provided to accommodate different disabilities.

Decoration, Formatting, Invisible:

If non-text content is pure decoration, is used only for visual formatting, or is not presented to users, then it is implemented in a way that it can be ignored by assistive technology.

## Success Criterion 1.4.2 Audio Control

(Level A)

If any audio on a web page plays automatically for more than 3 seconds, either a mechanism is available to pause or stop the audio, or a mechanism is available to control audio volume independently from the overall system volume level.

Since any content that does not meet this success criterion can interfere with a user's ability to use the whole page, all content on the web page (whether or not it is used to meet other success criteria) must meet this success criterion. See Conformance Requirement 5: Non-Interference.

## Success Criterion 1.4.3 Contrast (Minimum)

(Level AA)

The visual presentation of text and images of text has a contrast ratio of at least 4.5:1, except for the following:

Large Text:

Large-scale text and images of large-scale text have a contrast ratio of at least 3:1;

Incidental:

Text or images of text that are part of an inactive user interface component, that are pure decoration, that are not visible to anyone, or that are part of a picture that contains significant other visual content, have no contrast requirement.

Logotypes:

Text that is part of a logo or brand name has no contrast requirement.

## Success Criterion 2.4.11 Focus Not Obscured (Minimum)

(Level AA)

When a user interface component receives keyboard focus, the component is not entirely hidden due to author-created content.

Where content in a configurable interface can be repositioned by the user, then only the initial positions of user-movable content are considered for testing and conformance of this success criterion.

Content opened by the user may obscure the component receiving focus. If the user can reveal the focused component without advancing the keyboard focus, the component with focus is not considered visually hidden due to author-created content.

## Success Criterion 2.5.8 Target Size (Minimum)

(Level AA)

The size of the target for pointer inputs is at least 24 by 24 CSS pixels, except when:

Spacing:

- Undersized targets (those less than 24 by 24 CSS pixels) are positioned so that if a 24 CSS pixel diameter circle is centered on the bounding box of each, the circles do not intersect another target or the circle for another undersized target;

Equivalent:

- The function can be achieved through a different control on the same page that meets this criterion;

Inline:

- The target is in a sentence or its size is otherwise constrained by the line-height of non-target text;

User Agent Control:

- The size of the target is determined by the user agent and is not modified by the author;

Essential:

- A particular presentation of the target is essential or is legally required for the information being conveyed.

Targets that allow for values to be selected spatially based on position within the target are considered one target for the purpose of the success criterion. Examples include sliders, color pickers displaying a gradient of colors, or editable areas where you position the cursor.

For inline targets the line-height should be interpreted as perpendicular to the flow of text. For example, in a language displayed vertically, the line-height would be horizontal.

## Success Criterion 3.3.8 Accessible Authentication (Minimum)

(Level AA)

A cognitive function test (such as remembering a password or solving a puzzle) is not required for any step in an authentication process unless that step provides at least one of the following:

Alternative:

- Another authentication method that does not rely on a cognitive function test.

Mechanism:

- A mechanism is available to assist the user in completing the cognitive function test.

Object Recognition:

- The cognitive function test is to recognize objects.

Personal Content:

- The cognitive function test is to identify non-text content the user provided to the website.

"Object recognition" and "Personal content" may be represented by images, video, or audio.

- support for password entry by password managers to reduce memory need, and
- copy and paste to reduce the cognitive burden of re-typing.
