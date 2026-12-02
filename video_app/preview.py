"""Create an H.264 browser preview while preserving frame timing."""
from fractions import Fraction

import av


def make_preview(source, target):
    with av.open(str(source)) as original, av.open(
        str(target), "w", options={"movflags": "+faststart"}
    ) as output:
        if not original.streams.video:
            raise ValueError("The upload has no video stream.")
        video = original.streams.video[0]
        frames = iter(original.decode(video))
        first = next(frames, None)
        if first is None:
            raise ValueError("The upload has no decodable video frames.")

        from itertools import chain

        rate = video.average_rate or Fraction(25)
        time_base = first.time_base or video.time_base or 1 / rate
        origin = first.pts or 0
        stream = output.add_stream("libx264", rate=rate, options={"preset": "veryfast"})
        stream.width = (first.width + 1) // 2 * 2
        stream.height = (first.height + 1) // 2 * 2
        stream.pix_fmt = "yuv420p"
        stream.codec_context.time_base = time_base
        previous_pts = -1
        for index, frame in enumerate(chain((first,), frames)):
            pts = (round((frame.pts * frame.time_base - origin * time_base) / time_base)
                   if frame.pts is not None and frame.time_base else round(index / rate / time_base))
            converted = frame.reformat(width=stream.width, height=stream.height, format=stream.pix_fmt)
            converted.pts = max(previous_pts + 1, pts)
            converted.time_base = time_base
            previous_pts = converted.pts
            for packet in stream.encode(converted):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
