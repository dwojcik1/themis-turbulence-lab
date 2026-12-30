// Saves a figure as PDF. The camera button of Plotly writes "psd.pdf.svg"; that file is caught here and turned into a
// vector PDF with embedded fonts. The libraries and fonts load once, when a figure is first set to PDF.
window.figurePdf ??= (() => {
    const FONTS = {'Times New Roman': 'tinos', 'Courier New': 'cousine', 'Georgia': 'gelasio', 'Palatino': 'pagella'};
    const script = name => new Promise((done, failed) => {
        document.head.append(Object.assign(document.createElement('script'),
                                           {src: 'app/static/pdf/' + name, onload: done, onerror: failed}));
    });
    let ready;
    const libraries = () => ready ??= script('jspdf.js').then(() => script('svg2pdf.js')).catch(e => { ready = null; throw e; });
    const fonts = {};
    // The bytes of a font as text for the PDF; the page gets the same font to lay out the text
    const font = (name, weight) => fonts[name + weight] ??= (async () => {
        const buffer = await (await fetch(`app/static/pdf/${name}${weight === 'bold' ? '-bold' : ''}.ttf`)).arrayBuffer();
        document.fonts.add(await new FontFace(name, buffer, {weight}).load());
        let text = '';
        for (const byte of new Uint8Array(buffer)) text += String.fromCharCode(byte);
        return btoa(text);
    })();

    // svg2pdf does not know the relative sizes and shifts of indices and exponents, so every piece of a text
    // becomes a text of its own, at the place and in the size that the browser gives it
    const split = (svg, family) => {
        for (const text of svg.querySelectorAll('text')) {
            const walk = document.createTreeWalker(text, NodeFilter.SHOW_TEXT), pieces = [];
            for (let at = 0, node; (node = walk.nextNode()); at += node.length) {
                const words = node.data.replace(/\u200b/g, '').trim();
                if (!words) continue;
                const look = getComputedStyle(node.parentElement), piece = document.createElementNS(svg.namespaceURI, 'text');
                const {x, y} = text.getStartPositionOfChar(at + node.data.search(/[^\s\u200b]/));
                const bold = +look.fontWeight >= 600 ? 'bold' : 'normal';
                for (const [name, value] of Object.entries({
                    x, y, transform: text.getAttribute('transform') || '', 'font-family': family, 'font-weight': bold,
                    'font-size': look.fontSize, fill: look.fill, 'fill-opacity': look.fillOpacity, opacity: look.opacity,
                })) piece.setAttribute(name, value);
                piece.textContent = words;
                pieces.push(piece);
            }
            text.replaceWith(...pieces);
        }
    };

    const convert = async (source, mm) => {
        await libraries();
        const svg = document.adoptNode(new DOMParser().parseFromString(source, 'image/svg+xml').documentElement);
        const width = +svg.getAttribute('width'), height = +svg.getAttribute('height');
        const styled = [...svg.querySelectorAll('[style*="font-family"]')];
        const family = FONTS[(styled[0]?.style.fontFamily || '').split(',')[0].replace(/["']/g, '').trim()] || 'arimo';
        styled.forEach(e => { e.style.fontFamily = family; });
        const scale = (mm ? mm / 25.4 * 72 : width * 0.75) / width, size = [width * scale, height * scale];
        const pdf = new jspdf.jsPDF({unit: 'pt', format: size, orientation: size[0] > size[1] ? 'l' : 'p',
                                     compress: true, putOnlyUsedFonts: true});
        for (const weight of ['normal', 'bold']) {
            pdf.addFileToVFS(family + weight, await font(family, weight));
            pdf.addFont(family + weight, family, weight);
        }
        const hidden = document.createElement('div');
        hidden.style.cssText = 'position: fixed; left: -99999px; top: 0';
        hidden.append(svg);
        document.body.append(hidden);
        try {
            split(svg, family);
            await pdf.svg(svg, {x: 0, y: 0, width: size[0], height: size[1]});
        } finally {
            hidden.remove();
        }
        return pdf.output('blob');
    };

    const save = (blob, name) => {
        const a = Object.assign(document.createElement('a'), {href: URL.createObjectURL(blob), download: name});
        document.body.append(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(a.href), 10000);
    };

    const widths = {};      // width on paper in mm by file name; 0: as large as on the screen
    document.addEventListener('click', event => {
        const link = event.target.closest?.('a[download$=".pdf.svg"]');
        if (!link) return;
        event.preventDefault();
        const name = link.download.slice(0, -4);
        fetch(link.href).then(a => a.text()).then(async text => {
            try {
                save(await convert(text, widths[name]), name);
                for (const note of document.querySelectorAll('.notifier-note span')) {       // of Plotly
                    if (!note.children.length) note.textContent = note.textContent.replace('.pdf.svg', '.pdf');
                }
            } catch (error) {           // the drawing is not lost
                console.error(error);
                save(new Blob([text], {type: 'image/svg+xml'}), name.replace(/pdf$/, 'svg'));
            }
        });
    }, true);
    return (name, mm) => {
        widths[name] = +mm;
        libraries().catch(console.error);
    };
})();
figurePdf(document.currentScript.dataset.name, document.currentScript.dataset.mm);
