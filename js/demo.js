// 錄 Demo 用:網址加上 ?demo 時,畫出一個游標和點擊的漣漪。
// 自動操作網頁時,錄影裡看不到真的滑鼠,觀眾會不知道點了哪裡。平常(沒有 ?demo)完全不會載入任何東西。
if (new URLSearchParams(location.search).has('demo')) {
  const css = document.createElement('style');
  css.textContent = `
#demo-cursor { position: fixed; left: 0; top: 0; z-index: 2147483647; pointer-events: none;
  width: 22px; height: 22px; transform: translate(-100px, -100px); transition: transform .28s ease-out; }
#demo-cursor svg { display: block; filter: drop-shadow(0 1px 2px rgba(0,0,0,.35)); }
.demo-ripple { position: fixed; z-index: 2147483646; pointer-events: none; width: 34px; height: 34px; margin: -17px 0 0 -17px;
  border-radius: 50%; border: 3px solid #f59e0b; background: rgba(245,158,11,.25); animation: demo-ripple .6s ease-out forwards; }
@keyframes demo-ripple { from { transform: scale(.3); opacity: 1; } to { transform: scale(1.6); opacity: 0; } }`;
  document.head.appendChild(css);
  const cur = document.createElement('div');
  cur.id = 'demo-cursor';
  cur.innerHTML = '<svg width="22" height="22" viewBox="0 0 22 22"><path d="M3 2 L3 18 L7.5 14 L10.5 20.5 L13 19.4 L10.1 13 L16 13 Z" fill="#fff" stroke="#111" stroke-width="1.6" stroke-linejoin="round"/></svg>';
  // 打開的 <dialog> 在最上層,游標要跟著搬進去才看得到
  const host = () => document.querySelector('dialog[open]') || document.body;
  const place = (x, y) => {
    if (cur.parentNode !== host()) host().appendChild(cur);
    cur.style.transform = `translate(${x - 3}px, ${y - 2}px)`;
  };
  addEventListener('mousemove', (e) => place(e.clientX, e.clientY), true);
  addEventListener('pointerdown', (e) => {
    place(e.clientX, e.clientY);
    const r = document.createElement('div');
    r.className = 'demo-ripple';
    r.style.left = `${e.clientX}px`; r.style.top = `${e.clientY}px`;
    host().appendChild(r);
    setTimeout(() => r.remove(), 650);
  }, true);
  document.addEventListener('DOMContentLoaded', () => document.body.appendChild(cur));
  if (document.body) document.body.appendChild(cur);
}
