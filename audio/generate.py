"""Optional re-generation of just the selected Foley stems. Requires the fal-client package."""
from pathlib import Path
import argparse
import urllib.request

SOUNDS = {
    'hb': (7.4, 'Very dry, fine scratch of hard 2H graphite on rough cotton sketch paper, very close field recording. A single even curvy hand-drawn stroke, rough tooth, feathering with a hint of crunchy charcoal, dry airy friction throughout. Absolutely no squeals, no marker squeaks, no plastic, no taps, no ambient sound.'),
    'biro': (3.85, 'Close foley of a tiny polished ball bearing gliding and gently scraping on a sheet of textured letter paper. Soft whisper-quiet fine dry rolling contact as a ballpoint pen writes, low close brisk rustles, paper texture only. No squeak, no marker or felt, no machinery.'),
    'paper': (4.2, 'Texture recording of a dry 2B pencil making closely spaced shading strokes on textured white paper, soft granular scratching sound. Pure, quiet high frequency paper friction and dry graphite.'),
    'ember': (4.6, 'A gentle sustained little flame on a burning match. Soft, subtle constant breath of fire with occasional light crisp woody ticks of charring. No start or ignition, just a close, intimate continuous small flame in still air, very dry.'),
    'oil': (6.1, 'Isolated frying pan ambience. Fine little bubbles softly sizzling on a film of hot oil, like sparkling carbonated water. Quiet, natural constant splattering with tiny dry random ticks. No utensils or kitchen activity.'),
    'crumb': (2.8, 'Very close dry tactile micro crunch. Soft crackling of a pinch of fine dry charcoal grains and powder rubbing and crumbling on paper, fine granular detail. Only an object on plain paper in a silent room.'),
    'air': (9.6, 'Almost silent large modern physics laboratory room tone. Natural quiet constant faint air ventilation deep in the distance. A neutral low level bed, no electrical hum, no events or movements, no people.'),
    'click': (2.0, 'A single premium retractable ballpoint pen button pressed once, one precise springy metallic ka-chick, crisp detent and subtle spring twang as the stainless tip locks. Very close and realistic, complete silence after.'),
    'ink': (1.8, 'Macro ASMR: a very tiny thread of viscous sticky ink pulls apart with a soft sticky wet tick and snaps back. Extremely delicate close-up, not a splash.'),
    'nylon': (5.4, 'Taut nylon twine pulled to its limit then slowly sawn by a sharp metal blade. Rising tensile creak, many tiny individual strands ping and break irregularly, then a distinctly louder dry twang as the last strand gives way. Close dry textile Foley.'),
    'fray': (2.6, 'High definition foley: tiny individual synthetic threads fraying and snapping in quick uneven succession, a series of delicate short high pitched ticks under tension, crisp and very dry.'),
    'slide': (2.2, 'Short measured movement of a precision machined steel linear carriage, soft mechanical steel-on-steel sliding and gliding to a subtle stop, no beeps.'),
    'drop': (1.7, 'A single tiny hard kernel of corn falls into a stainless steel frying pan with a little cooking oil; a clear metallic tink and one softer bounce, then silence.'),
    'pop': (1.7, 'Single loud crisp POP from ONE popcorn kernel in a hot pan, sharp papery splitting crack followed by a tiny bright puff of steam and a faint hollow pan resonance. One single isolated transient and silence, no other pops.'),
    'puff': (3.5, 'Cinematic slow motion magnified sound of porous brittle starch unfurling very rapidly, dry crunchy flaking and tiny papery crackles opening out into a soft airy puff, fading quickly.'),
    'rubber': (3.2, 'Intimate foley: air-filled rubber balloon surface being indented slowly by a metal pin, dry latex creaking gently under increasing tension, elastic squeak and stretch, but no rupture.'),
    'burst': (2.2, 'One single latex party balloon popping in a soundproof studio, extremely crisp rubber snap with a tight full bodied air pressure thump and very short tail. Just one pop and then silence.'),
    'powder': (4.0, 'High-speed slow motion sound design: a short forceful puff of air throws a billowing cloud of fine dry powder, rush of air displacing, particles patter softly like powdery sand, silky soft falling tail.'),
    'strike': (1.8, 'One wooden match striking the coarse side of a matchbox in one swift continuous rasp, gritty textured wood scratch with a tiny dry snap. Extremely near and tactile.'),
    'flame': (4.8, 'Extreme close sound of a single wooden match igniting with a brief sharp fizz then soft intimate flame whoosh, a few tiny sharp crackles as wood chars then a very gentle sustained little flame, no roaring fire.'),
}

def main():
    parser = argparse.ArgumentParser(description="List the stems, or explicitly request new paid generations.")
    parser.add_argument("names", nargs="*")
    parser.add_argument("--generate", action="store_true", help="Send billable requests to fal.ai")
    a = parser.parse_args()
    names = a.names or list(SOUNDS)
    if not set(names).issubset(SOUNDS):
        parser.error("Unknown stem. Run with no arguments to list names.")
    if not a.generate:
        for name in names:
            print(name, SOUNDS[name][0], "seconds")
        return
    import fal_client
    folder = Path(__file__).resolve().parent / "foley"
    folder.mkdir(exist_ok=True)
    for name in names:
        dst = folder / (name + ".mp3")
        if dst.exists():
            continue
        duration, prompt = SOUNDS[name]
        result = fal_client.subscribe("elevenlabs/sound-effects/v3", arguments={
            "text": prompt + " Isolated studio sound effect. No music, no voice, no background noise.",
            "duration_seconds": duration, "prompt_influence": .46, "output_format": "mp3_44100_192",
        })
        url = result["audio"]["url"]
        if not url.startswith("https://"):
            raise RuntimeError("Expected an HTTPS audio download")
        tmp = dst.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dst)
        print(name, "saved")

if __name__ == "__main__":
    main()
